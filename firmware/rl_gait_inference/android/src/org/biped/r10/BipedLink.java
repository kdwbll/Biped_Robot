package org.biped.r10;

import android.bluetooth.*;
import android.bluetooth.le.*;
import android.content.Context;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelUuid;
import android.os.SystemClock;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Collections;
import java.util.UUID;

final class BipedLink {
    private static final UUID SERVICE = UUID.fromString("cc817780-153e-447b-9bc9-f0dee4d48310");
    private static final UUID COMMAND = UUID.fromString("cc817781-153e-447b-9bc9-f0dee4d48310");
    private static final UUID STATUS = UUID.fromString("cc817782-153e-447b-9bc9-f0dee4d48310");
    private static final UUID SUBSCRIBE = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb");

    interface Listener {
        void message(String text);
        void telemetry(Frame frame);
        void disconnected(String reason);
    }

    static final class Frame {
        final int mode, flags, channels, notice, cutoff;
        final float[] values = new float[7];

        Frame(byte[] bytes) {
            ByteBuffer data = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
            data.get();
            mode = data.get() & 255;
            flags = data.get() & 255;
            channels = data.get() & 255;
            notice = data.get() & 255;
            cutoff = data.get() & 255;
            for (int i = 0; i < values.length; i++) values[i] = data.getShort() / 100f;
        }
    }

    private final Context context;
    private final Listener listener;
    private final Handler main = new Handler(Looper.getMainLooper());
    private BluetoothLeScanner scanner;
    private BluetoothGatt gatt;
    private BluetoothDevice device;
    private BluetoothGattCharacteristic command;
    private BluetoothGattCharacteristic status;
    private boolean subscribed;
    private boolean writePending;
    private long lastFrame;
    private byte[] queuedAction;

    BipedLink(Context context, Listener listener) {
        this.context = context;
        this.listener = listener;
    }

    boolean connectedOrConnecting() { return scanner != null || gatt != null; }

    void start(BluetoothAdapter adapter) {
        if (connectedOrConnecting()) return;
        try {
            scanner = adapter.getBluetoothLeScanner();
            if (scanner == null) {
                close("请先开启手机蓝牙");
                return;
            }
            ScanFilter filter = new ScanFilter.Builder().setServiceUuid(new ParcelUuid(SERVICE)).build();
            ScanSettings settings = new ScanSettings.Builder().setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY).build();
            scanner.startScan(Collections.singletonList(filter), settings, scanCallback);
            listener.message("正在搜索 Biped R10…");
            main.postDelayed(deadline, 10000);
        } catch (SecurityException | IllegalStateException e) {
            close("搜索失败，请检查蓝牙和附近设备权限");
        }
    }

    private final Runnable deadline = () -> close("连接超时，请检查机器人电源和配对码");
    private final ScanCallback scanCallback = new ScanCallback() {
        @Override public void onScanResult(int type, ScanResult result) {
            main.post(() -> connect(result.getDevice()));
        }
        @Override public void onScanFailed(int error) {
            main.post(() -> { if (scanner != null) close("蓝牙搜索失败（" + error + "）"); });
        }
    };

    private void connect(BluetoothDevice found) {
        if (scanner == null) return;
        try {
            scanner.stopScan(scanCallback);
            scanner = null;
            device = found;
            main.removeCallbacks(deadline);
            main.postDelayed(deadline, 45000);
            gatt = device.connectGatt(context, false, callbacks, BluetoothDevice.TRANSPORT_LE);
            if (gatt == null) close("无法连接机器人");
            else listener.message("正在连接 Biped R10…");
        } catch (SecurityException | IllegalStateException e) {
            close("连接失败，请检查蓝牙权限");
        }
    }

    private final BluetoothGattCallback callbacks = new BluetoothGattCallback() {
        @Override public void onConnectionStateChange(BluetoothGatt source, int code, int state) {
            main.post(() -> {
                if (source != gatt) return;
                if (code != BluetoothGatt.GATT_SUCCESS || state == BluetoothProfile.STATE_DISCONNECTED) {
                    close("蓝牙已断开");
                } else if (state == BluetoothProfile.STATE_CONNECTED && !source.discoverServices()) {
                    close("无法读取控制服务");
                }
            });
        }

        @Override public void onServicesDiscovered(BluetoothGatt source, int code) {
            main.post(() -> {
                if (source != gatt) return;
                BluetoothGattService service = source.getService(SERVICE);
                if (code != BluetoothGatt.GATT_SUCCESS || service == null) {
                    close("板端未提供 R10 蓝牙服务");
                    return;
                }
                command = service.getCharacteristic(COMMAND);
                status = service.getCharacteristic(STATUS);
                if (command == null || status == null) close("板端协议版本不匹配");
                else if (device.getBondState() == BluetoothDevice.BOND_BONDED) subscribe();
                else {
                    listener.message("请在系统弹窗输入机器人的六位配对码");
                    if (device.getBondState() != BluetoothDevice.BOND_BONDING && !device.createBond()) {
                        close("无法启动系统配对");
                    }
                }
            });
        }

        @Override public void onDescriptorWrite(BluetoothGatt source, BluetoothGattDescriptor descriptor, int code) {
            main.post(() -> {
                if (source != gatt || !SUBSCRIBE.equals(descriptor.getUuid())) return;
                if (code != BluetoothGatt.GATT_SUCCESS) {
                    close("姿态订阅失败，请在系统蓝牙中取消配对后重连");
                    return;
                }
                subscribed = true;
                main.removeCallbacks(deadline);
                listener.message("已连接，正在接收姿态…");
                lastFrame = SystemClock.elapsedRealtime();
                main.post(pulse);
            });
        }

        @Override public void onCharacteristicWrite(BluetoothGatt source, BluetoothGattCharacteristic characteristic, int code) {
            main.post(() -> {
                if (source != gatt || !COMMAND.equals(characteristic.getUuid())) return;
                writePending = false;
                main.removeCallbacks(writeTimeout);
                if (code != BluetoothGatt.GATT_SUCCESS) close("机器人未确认指令，已断开蓝牙");
                else if (queuedAction != null) flushAction();
            });
        }

        @Override public void onCharacteristicChanged(BluetoothGatt source, BluetoothGattCharacteristic characteristic, byte[] bytes) {
            acceptFrame(source, bytes.clone());
        }

        @Override public void onCharacteristicChanged(BluetoothGatt source, BluetoothGattCharacteristic characteristic) {
            byte[] bytes = characteristic.getValue();
            if (bytes != null) acceptFrame(source, bytes.clone());
        }
    };

    void bondChanged(BluetoothDevice peer, int previous, int state) {
        if (device == null || !device.equals(peer)) return;
        if (state == BluetoothDevice.BOND_BONDED && status != null) subscribe();
        else if (state == BluetoothDevice.BOND_NONE && previous == BluetoothDevice.BOND_BONDING)
            close("配对未完成，请核对六位配对码");
    }

    private void subscribe() {
        if (subscribed || gatt == null) return;
        BluetoothGattDescriptor descriptor = status.getDescriptor(SUBSCRIBE);
        if (descriptor == null || !gatt.setCharacteristicNotification(status, true)) {
            close("无法启用姿态通知");
            return;
        }
        byte[] enabled = BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE;
        boolean result;
        if (Build.VERSION.SDK_INT >= 33) result = gatt.writeDescriptor(descriptor, enabled) == BluetoothStatusCodes.SUCCESS;
        else {
            descriptor.setValue(enabled);
            result = gatt.writeDescriptor(descriptor);
        }
        if (!result) close("无法订阅实时姿态");
    }

    private void acceptFrame(BluetoothGatt source, byte[] data) {
        main.post(() -> {
            if (source != gatt || !subscribed || data.length != 20 || data[0] != 1) return;
            lastFrame = SystemClock.elapsedRealtime();
            listener.telemetry(new Frame(data));
        });
    }

    void send(char opcode, int value) {
        if (!subscribed) return;
        if (queuedAction != null && queuedAction[0] == 'X') return;
        queuedAction = new byte[]{(byte) opcode, (byte) value};
        if (!writePending) flushAction();
    }

    private void flushAction() {
        byte[] action = queuedAction;
        queuedAction = null;
        write(action);
    }

    private final Runnable writeTimeout = () -> close("蓝牙指令超时，已断开连接");
    private final Runnable pulse = new Runnable() {
        @Override public void run() {
            if (!subscribed) return;
            if (SystemClock.elapsedRealtime() - lastFrame > 1100) {
                close("姿态遥测超时，已断开蓝牙");
                return;
            }
            if (!writePending) write(new byte[]{'P', 0});
            if (subscribed) main.postDelayed(this, 230);
        }
    };

    private void write(byte[] data) {
        boolean result;
        if (Build.VERSION.SDK_INT >= 33) {
            result = gatt.writeCharacteristic(command, data, BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT)
                    == BluetoothStatusCodes.SUCCESS;
        } else {
            command.setWriteType(BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT);
            command.setValue(data);
            result = gatt.writeCharacteristic(command);
        }
        if (!result) close("指令发送失败，已断开蓝牙");
        else {
            writePending = true;
            main.postDelayed(writeTimeout, 700);
        }
    }

    void close(String reason) {
        main.removeCallbacksAndMessages(null);
        if (scanner != null) {
            try { scanner.stopScan(scanCallback); } catch (SecurityException | IllegalStateException ignored) {}
            scanner = null;
        }
        subscribed = false;
        writePending = false;
        queuedAction = null;
        device = null;
        command = null;
        status = null;
        if (gatt != null) {
            BluetoothGatt closing = gatt;
            gatt = null;
            try { closing.disconnect(); } catch (SecurityException ignored) {}
            try { closing.close(); } catch (SecurityException ignored) {}
        }
        listener.disconnected(reason);
    }
}
