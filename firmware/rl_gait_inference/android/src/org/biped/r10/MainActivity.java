package org.biped.r10;

import android.Manifest;
import android.app.Activity;
import android.bluetooth.BluetoothAdapter;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothManager;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Insets;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.text.Editable;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.*;
import java.util.Locale;

public final class MainActivity extends Activity implements BipedLink.Listener {
    private static final int BACKGROUND = 0xff11191c;
    private static final int CARD = 0xff202c30;
    private static final int TEXT = 0xffeef5f2;
    private static final int MUTED = 0xffadc3bd;
    private static final int MINT = 0xffa9efd2;
    private static final int ORANGE = 0xffffb49d;
    private static final int NEARBY_REQUEST = 1;
    private static final int ENABLE_REQUEST = 2;
    private static final int DRIVE_CENTER = 7;
    private static final int ORIGINAL_SUPPORTED = 1 << 4;
    private static final int ORIGINAL_ACTIVE = 1 << 5;
    private BipedLink link;
    private BipedLink.Frame frame;
    private TextView connection, posture, angles, gyro, driveStatus;
    private ProgressBar bar;
    private Button connect, arm, stand, walk, originalWalk, hold, stop, centerDrive;
    private SeekBar drive, steer;
    private EditText cutoff;

    private final BroadcastReceiver bonds = new BroadcastReceiver() {
        @Override public void onReceive(Context context, Intent intent) {
            BluetoothDevice peer;
            if (Build.VERSION.SDK_INT >= 33)
                peer = intent.getParcelableExtra(BluetoothDevice.EXTRA_DEVICE, BluetoothDevice.class);
            else peer = intent.getParcelableExtra(BluetoothDevice.EXTRA_DEVICE);
            link.bondChanged(peer, intent.getIntExtra(BluetoothDevice.EXTRA_PREVIOUS_BOND_STATE, -1),
                    intent.getIntExtra(BluetoothDevice.EXTRA_BOND_STATE, -1));
        }
    };

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setStatusBarColor(BACKGROUND);
        getWindow().setNavigationBarColor(BACKGROUND);
        link = new BipedLink(this, this);
        createLayout();
        IntentFilter filter = new IntentFilter(BluetoothDevice.ACTION_BOND_STATE_CHANGED);
        if (Build.VERSION.SDK_INT >= 33) registerReceiver(bonds, filter, Context.RECEIVER_EXPORTED);
        else registerReceiver(bonds, filter);
        render();
    }

    private void createLayout() {
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(BACKGROUND);
        scroll.setFillViewport(true);
        scroll.setOnApplyWindowInsetsListener((view, insets) -> {
            Insets bars = insets.getInsets(WindowInsets.Type.systemBars());
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });
        LinearLayout root = column();
        root.setPadding(dp(18), dp(14), dp(18), dp(24));
        scroll.addView(root);
        setContentView(scroll);
        root.addView(text("R10 机器人", 29, TEXT));
        connection = text("蓝牙未连接", 15, MUTED);
        root.addView(connection);
        connect = button("连接蓝牙", MINT);
        root.addView(connect);
        connect.setOnClickListener(v -> {
            if (link.connectedOrConnecting()) link.close("已断开蓝牙");
            else startConnection();
        });

        LinearLayout control = card(root);
        control.addView(text("架空步态", 21, TEXT));
        posture = text("等待连接", 15, MUTED);
        control.addView(posture);
        arm = button("启用控制", MINT);
        stand = button("保持预弯", TEXT);
        control.addView(buttonRow(arm, stand));

        LinearLayout tilt = new LinearLayout(this);
        tilt.setGravity(android.view.Gravity.CENTER_VERTICAL);
        tilt.addView(text("倾角保护（15°–60°）", 16, TEXT), new LinearLayout.LayoutParams(0, -2, 1));
        cutoff = new EditText(this);
        cutoff.setTextColor(TEXT);
        cutoff.setSingleLine(true);
        cutoff.setInputType(InputType.TYPE_CLASS_NUMBER);
        cutoff.setText("15");
        cutoff.setContentDescription("倾角保护，单位度");
        tilt.addView(cutoff, new LinearLayout.LayoutParams(dp(65), -2));
        control.addView(tilt);

        originalWalk = button("开始原版步态", MINT);
        walk = button("开始 RL 步态", TEXT);
        hold = button("结束并保持", TEXT);
        stop = button("停止输出", ORANGE);
        control.addView(buttonRow(originalWalk, walk));
        control.addView(hold);
        control.addView(stop);
        arm.setOnClickListener(v -> link.send('A', 0));
        stand.setOnClickListener(v -> link.send('S', 0));
        walk.setOnClickListener(v -> startWalk('W'));
        originalWalk.setOnClickListener(v -> startWalk('K'));
        hold.setOnClickListener(v -> link.send('H', 0));
        stop.setOnClickListener(v -> link.send('X', 0));
        cutoff.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) { render(); }
            @Override public void afterTextChanged(Editable s) {}
        });

        LinearLayout movement = card(root);
        movement.addView(text("原版方向控制", 20, TEXT));
        driveStatus = text("等待启动原版步态", 15, MUTED);
        movement.addView(driveStatus);
        drive = directionSlider(movement, "后退  ←  步幅  →  前进");
        steer = directionSlider(movement, "右转  ←  转向  →  左转");
        centerDrive = button("步幅和转向归零", TEXT);
        movement.addView(centerDrive);
        SeekBar.OnSeekBarChangeListener directionChanged = new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar slider, int progress, boolean fromUser) {
                if (fromUser) sendDirection();
            }
            @Override public void onStartTrackingTouch(SeekBar slider) {}
            @Override public void onStopTrackingTouch(SeekBar slider) {}
        };
        drive.setOnSeekBarChangeListener(directionChanged);
        steer.setOnSeekBarChangeListener(directionChanged);
        centerDrive.setOnClickListener(v -> {
            clearDirection();
            sendDirection();
        });

        LinearLayout imu = card(root);
        imu.addView(text("机身姿态", 21, TEXT));
        angles = text("—", 17, TEXT);
        imu.addView(angles);
        bar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        bar.setMax(180);
        bar.setProgressTintList(ColorStateList.valueOf(MINT));
        bar.setContentDescription("机身总倾角，范围 0–180 度");
        imu.addView(bar, new LinearLayout.LayoutParams(-1, dp(13)));
        gyro = text("陀螺仪 —", 15, MUTED);
        imu.addView(gyro);
        root.addView(text("保持手机页面在前台。离开页面或蓝牙断开会撤掉 PWM。", 13, MUTED));
    }

    private SeekBar directionSlider(LinearLayout card, String label) {
        card.addView(text(label, 15, TEXT));
        SeekBar slider = new SeekBar(this);
        slider.setMax(2 * DRIVE_CENTER);
        slider.setProgress(DRIVE_CENTER);
        slider.setContentDescription(label);
        card.addView(slider);
        return slider;
    }

    private void startWalk(char opcode) {
        int degrees = cutoffValue();
        if (degrees >= 15 && degrees <= 60) {
            cutoff.clearFocus();
            clearDirection();
            link.send(opcode, degrees);
        }
    }

    private void clearDirection() {
        drive.setProgress(DRIVE_CENTER);
        steer.setProgress(DRIVE_CENTER);
    }

    private void sendDirection() {
        int step = drive.getProgress();
        int turn = steer.getProgress();
        link.send('D', (step << 4) | turn);
        updateDirectionLabel();
    }

    private void updateDirectionLabel() {
        if (frame == null || (frame.flags & ORIGINAL_ACTIVE) == 0) {
            driveStatus.setText("启动原版步态后可调节方向");
            return;
        }
        driveStatus.setText(String.format(Locale.ROOT, "步幅 %+d   转向 %+d",
                drive.getProgress() - DRIVE_CENTER, steer.getProgress() - DRIVE_CENTER));
    }

    private void startConnection() {
        String scan = Manifest.permission.BLUETOOTH_SCAN;
        String connectPermission = Manifest.permission.BLUETOOTH_CONNECT;
        if (checkSelfPermission(scan) != PackageManager.PERMISSION_GRANTED ||
                checkSelfPermission(connectPermission) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{scan, connectPermission}, NEARBY_REQUEST);
            return;
        }
        BluetoothManager manager = getSystemService(BluetoothManager.class);
        BluetoothAdapter adapter = manager == null ? null : manager.getAdapter();
        if (adapter == null) message("手机蓝牙不可用");
        else if (!adapter.isEnabled()) startActivityForResult(new Intent(BluetoothAdapter.ACTION_REQUEST_ENABLE), ENABLE_REQUEST);
        else link.start(adapter);
    }

    @Override public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(code, permissions, results);
        if (code != NEARBY_REQUEST) return;
        if (results.length == 2 && results[0] == PackageManager.PERMISSION_GRANTED && results[1] == PackageManager.PERMISSION_GRANTED)
            startConnection();
        else message("请允许附近设备权限以连接机器人");
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == ENABLE_REQUEST && result == RESULT_OK) startConnection();
    }

    @Override public void message(String text) {
        connection.setText(text);
        connect.setText(link.connectedOrConnecting() ? "断开蓝牙" : "连接蓝牙");
    }

    @Override public void telemetry(BipedLink.Frame data) {
        if (frame == null) message("已连接 Biped R10");
        frame = data;
        render();
    }

    @Override public void disconnected(String reason) {
        frame = null;
        cutoff.setText("15");
        message(reason);
        render();
    }

    private int cutoffValue() {
        try { return Integer.parseInt(cutoff.getText().toString()); }
        catch (NumberFormatException e) { return -1; }
    }

    private void render() {
        int mode = frame == null ? -1 : frame.mode;
        boolean moving = mode == 2 || mode == 3;
        boolean adjustable = mode == 1 || mode == 4 || mode == 5;
        boolean owns = mode >= 1 && mode <= 5;
        boolean originalSupported = frame != null && (frame.flags & ORIGINAL_SUPPORTED) != 0;
        boolean originalActive = moving && (frame.flags & ORIGINAL_ACTIVE) != 0;
        arm.setEnabled(mode == 0);
        stand.setEnabled(adjustable);
        int limit = cutoffValue();
        cutoff.setEnabled(!moving && mode != 6);
        walk.setEnabled(adjustable && limit >= 15 && limit <= 60);
        originalWalk.setEnabled(originalSupported && adjustable && limit >= 15 && limit <= 60);
        drive.setEnabled(originalActive);
        steer.setEnabled(originalActive);
        centerDrive.setEnabled(originalActive);
        if (!originalActive) clearDirection();
        updateDirectionLabel();
        hold.setEnabled(moving);
        stop.setEnabled(owns);
        if (frame == null) {
            posture.setText("等待连接");
            angles.setText("总倾角 —\n前倾 —　左倾 —　航向 —");
            gyro.setText("陀螺仪 —");
            bar.setProgress(0);
            return;
        }
        String[] modes = {"PWM 已撤掉，点启用控制", "已启用，等待指令", "正在进入预弯姿势", "步态运行中",
                "已结束，保持当前姿势", "预弯保持", "机器人正由其他控制端占用"};
        String label = mode < modes.length ? modes[mode] : "未知状态";
        if (originalActive && mode == 3) label = "原版步态运行中";
        if (moving || mode == 4) label += " · 保护 " + frame.cutoff + "°";
        if (frame.notice == 1 && adjustable) label = "启动被拒绝，请核对 IMU 和机身是否直立";
        if (frame.notice == 2) label = "已触发倾角保护，PWM 已撤掉";
        if (frame.notice == 3) label = "IMU 或心跳保护触发，PWM 已撤掉";
        posture.setText(label);
        float[] q = frame.values;
        boolean poseValid = (frame.flags & 1) != 0;
        angles.setText(poseValid ? String.format(Locale.ROOT, "总倾角 %.1f°\n前倾 %.1f°　左倾 %.1f°　航向 %.1f°", q[3], q[1], q[0], q[2])
                : "总倾角 —\n等待有效姿态数据");
        bar.setProgress(poseValid ? Math.round(q[3]) : 0);
        gyro.setText((frame.flags & 2) != 0 ? String.format(Locale.ROOT, "°/s    X %.1f　Y %.1f　Z %.1f", q[4], q[5], q[6]) : "等待陀螺仪数据");
    }

    private int dp(int pixels) { return Math.round(pixels * getResources().getDisplayMetrics().density); }
    private LinearLayout column() {
        LinearLayout view = new LinearLayout(this);
        view.setOrientation(LinearLayout.VERTICAL);
        return view;
    }
    private LinearLayout card(LinearLayout parent) {
        LinearLayout view = column();
        view.setPadding(dp(14), dp(10), dp(14), dp(10));
        GradientDrawable background = new GradientDrawable();
        background.setColor(CARD);
        background.setCornerRadius(dp(14));
        view.setBackground(background);
        LinearLayout.LayoutParams layout = new LinearLayout.LayoutParams(-1, -2);
        layout.setMargins(0, dp(10), 0, dp(7));
        parent.addView(view, layout);
        return view;
    }
    private TextView text(String label, float sp, int color) {
        TextView view = new TextView(this);
        view.setText(label);
        view.setTextSize(sp);
        view.setTextColor(color);
        view.setPadding(0, dp(4), 0, dp(4));
        return view;
    }
    private Button button(String label, int color) {
        Button view = new Button(this);
        view.setText(label);
        view.setAllCaps(false);
        view.setTextColor(new ColorStateList(new int[][]{{-android.R.attr.state_enabled}, {}},
                new int[]{Color.GRAY, color}));
        return view;
    }
    private LinearLayout buttonRow(Button first, Button second) {
        LinearLayout row = new LinearLayout(this);
        row.addView(first, new LinearLayout.LayoutParams(0, -2, 1));
        row.addView(second, new LinearLayout.LayoutParams(0, -2, 1));
        return row;
    }

    @Override protected void onStop() {
        if (link.connectedOrConnecting()) link.close("已离开控制页，蓝牙已断开");
        super.onStop();
    }

    @Override protected void onDestroy() {
        unregisterReceiver(bonds);
        super.onDestroy();
    }
}
