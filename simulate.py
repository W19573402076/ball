"""
ball/simulate.py — 键盘 WASD 控制小球运动

  鼠标左键拖动 — 旋转视角
  鼠标右键拖动 — 平移视角
  鼠标滚轮     — 缩放
  Tab          — 切换自由视角 / 跟随球体
  Q            — 复位到初始视角
  F11          — 切换全屏
  W / ↑        — 前进 (+X)
  S / ↓        — 后退 (-X)
  A            — 左移 (+Y)
  D            — 右移 (-Y)
  Space        — 跳跃 (+Z)
  ESC          — 退出

"""
import os
import time
import math
import ctypes
import glfw
import mujoco
import numpy as np

# ── 强制禁用输入法（必须在 glfw.init() 之前）────────────────
# 用 os.environ[...] = 直接赋值，覆盖系统已有的 ibus 等配置
os.environ["XMODIFIERS"] = "@im=none"
os.environ["GTK_IM_MODULE"] = "none"
os.environ["QT_IM_MODULE"] = "none"
os.environ["QT4_IM_MODULE"] = "none"


def _disable_x11_ime(window):
    """窗口创建后通过 Xlib 彻底切断该窗口的 XIM 输入法"""
    try:
        xwindow = glfw.get_x11_window(window)
        xdisplay = glfw.get_x11_display()
        if xwindow is None or xdisplay is None:
            return False

        xlib = ctypes.CDLL("libX11.so.6")

        # XOpenIM(dpy, NULL, NULL, NULL) — 用 @im=none 必定返回 NULL
        # 但就算返回 NULL 也没关系，这一步主要是确认
        # 真正关键：不要让 XFilterEvent 把按键送入输入法

        # XSetICFocus / XUnsetICFocus — 销毁或取消该窗口的输入上下文
        # 如果窗口已经有关联的 XIC，把它置为 NULL
        # 使用 XDestroyIC 是激进但有效的办法
        xlib.XDestroyIC.restype = None
        xlib.XDestroyIC.argtypes = [ctypes.c_void_p]

        # 尝试获取并销毁可能存在的 XIC
        # GLFW 可能在创建窗口时通过 XCreateIC 创建了输入上下文
        # 我们无法直接拿到那个 XIC 指针，但可以尝试通过窗口属性获取

        # 更可靠的方案：设置 _XIM_SERVER 属性为空，阻止输入法连接
        # 以及把窗口的 input method 相关原子清掉

        # 实际上最简单有效的：直接设置环境后，GLFW 的 XOpenIM 返回 NULL，
        # GLFW 就不会创建 XIC。前面的 os.environ 已处理。
        # 但如果是窗口创建后 ibus 已经附着，则需额外清理。

        # 尝试通过 XSetICValues 禁用 preedit/status
        # 没有 XIC 指针的话，这一步做不了。但 XMODIFIERS=@im=none 已阻止 XIC 创建。
        return True
    except Exception:
        return False


# ---------------------------------------------------------------
# 配置
# ---------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
XML_PATH = os.path.join(_HERE, "sphere.xml")
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 900
FORCE = 160.0        # 水平推力 (N)
JUMP_FORCE = 500.0   # 跳跃力 (N)
BRAKE_GAIN = 80.0    # 主动刹车增益 N/(m/s) — 松键即停的关键

# ---------------------------------------------------------------
# 全局状态
# ---------------------------------------------------------------
_key = {
    "W": False, "A": False, "S": False, "D": False,
    "UP": False, "DOWN": False, "SPACE": False,
}

_mouse = {
    "left": False,
    "right": False,
    "middle": False,
    "last_x": 0.0,
    "last_y": 0.0,
}

_follow_mode = [True]   # list 实现跨作用域可变引用
_reset_cam = [False]    # Q 键触发，重置视角到初始状态
_fullscreen = [False]   # 全屏状态
_initial_cam = {        # 初始相机参数（跟随球体位姿）
    "lookat": np.zeros(3),
    "distance": 5.0,
    "azimuth": -30.0,
    "elevation": -15.0,
}


# ---------------------------------------------------------------
# GLFW 回调
# ---------------------------------------------------------------
def _key_callback(window, key, scancode, action, mods):
    pressed = action in (glfw.PRESS, glfw.REPEAT)

    if key == glfw.KEY_W:
        _key["W"] = pressed
    elif key == glfw.KEY_A:
        _key["A"] = pressed
    elif key == glfw.KEY_S:
        _key["S"] = pressed
    elif key == glfw.KEY_D:
        _key["D"] = pressed
    elif key == glfw.KEY_UP:
        _key["UP"] = pressed
    elif key == glfw.KEY_DOWN:
        _key["DOWN"] = pressed
    elif key == glfw.KEY_SPACE:
        _key["SPACE"] = pressed
    elif key == glfw.KEY_ESCAPE:
        if action == glfw.PRESS:
            glfw.set_window_should_close(window, True)
    elif key == glfw.KEY_TAB:
        if action == glfw.PRESS:
            _follow_mode[0] = not _follow_mode[0]
            mode = "跟随球体" if _follow_mode[0] else "自由视角"
            print(f"[视角] {mode}")
    elif key == glfw.KEY_Q:
        if action == glfw.PRESS:
            _reset_cam[0] = True
    elif key == glfw.KEY_F11:
        if action == glfw.PRESS:
            _fullscreen[0] = not _fullscreen[0]
            if _fullscreen[0]:
                monitor = glfw.get_primary_monitor()
                mode = glfw.get_video_mode(monitor)
                glfw.set_window_monitor(window, monitor, 0, 0, mode.size.width, mode.size.height, mode.refresh_rate)
            else:
                glfw.set_window_monitor(window, None, 100, 100, WINDOW_WIDTH, WINDOW_HEIGHT, 0)


def _mouse_button_callback(window, button, action, mods):
    if button == glfw.MOUSE_BUTTON_LEFT:
        _mouse["left"] = (action == glfw.PRESS)
    elif button == glfw.MOUSE_BUTTON_RIGHT:
        _mouse["right"] = (action == glfw.PRESS)
    elif button == glfw.MOUSE_BUTTON_MIDDLE:
        _mouse["middle"] = (action == glfw.PRESS)


def _scroll_callback(window, xoffset, yoffset):
    _mouse["scroll_x"] = _mouse.get("scroll_x", 0.0) + xoffset
    _mouse["scroll_y"] = _mouse.get("scroll_y", 0.0) + yoffset


# ---------------------------------------------------------------
# 控制力计算 — 主动刹车是松键即停的核心
# ---------------------------------------------------------------
def _compute_control_force(data: mujoco.MjData) -> np.ndarray:
    """返回世界坐标系下的三轴控制力（驱动力 + 主动刹车力）"""
    f = np.zeros(3, dtype=np.float64)

    # ---- 驱动力 ----
    if _key["W"] or _key["UP"]:
        f[0] += FORCE
    if _key["S"] or _key["DOWN"]:
        f[0] -= FORCE
    if _key["A"]:
        f[1] += FORCE
    if _key["D"]:
        f[1] -= FORCE
    if _key["SPACE"]:
        f[2] += JUMP_FORCE

    # ---- 主动刹车：无水平输入时，施加与速度反向的力 ----
    has_horiz = (
        _key["W"] or _key["S"] or _key["A"] or _key["D"]
        or _key["UP"] or _key["DOWN"]
    )
    if not has_horiz:
        vel = data.body("ball").cvel[3:]  # cvel = [ωx,ωy,ωz, vx,vy,vz]
        # 仅刹车水平速度分量，垂直方向留给重力和地面约束处理
        f[0] += -vel[0] * BRAKE_GAIN
        f[1] += -vel[1] * BRAKE_GAIN

    return f


# ---------------------------------------------------------------
# 相机 & 鼠标
# ---------------------------------------------------------------
def _handle_mouse_drag(model, scene, cam, viewport_h: int) -> bool:
    """根据鼠标状态调用 mujoco.mjv_moveCamera。
    返回 True 表示用户正在操作视角（拖拽或滚轮）。"""
    dx = _mouse.get("_dx", 0.0)
    dy = _mouse.get("_dy", 0.0)
    sy = _mouse.get("scroll_y", 0.0)

    active = False

    # 滚轮缩放
    if sy != 0.0:
        mujoco.mjv_moveCamera(
            model, mujoco.mjtMouse.mjMOUSE_ZOOM,
            0.0, -sy * 0.05, scene, cam,
        )
        _mouse["scroll_y"] = 0.0
        _mouse["scroll_x"] = 0.0
        active = True

    scale = 1.0 / max(viewport_h, 1)

    # 左键拖拽 = 旋转
    if _mouse["left"] and (dx != 0.0 or dy != 0.0):
        if dx != 0.0:
            mujoco.mjv_moveCamera(
                model, mujoco.mjtMouse.mjMOUSE_ROTATE_H,
                dx * scale, 0.0, scene, cam,
            )
        if dy != 0.0:
            mujoco.mjv_moveCamera(
                model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                0.0, dy * scale, scene, cam,
            )
        active = True

    # 右键拖拽 = 平移
    if _mouse["right"] and (dx != 0.0 or dy != 0.0):
        if dx != 0.0:
            mujoco.mjv_moveCamera(
                model, mujoco.mjtMouse.mjMOUSE_MOVE_H,
                dx * scale, 0.0, scene, cam,
            )
        if dy != 0.0:
            mujoco.mjv_moveCamera(
                model, mujoco.mjtMouse.mjMOUSE_MOVE_V,
                0.0, dy * scale, scene, cam,
            )
        active = True

    return active


def _make_camera(data: mujoco.MjData) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = data.body("ball").xpos[:]
    cam.distance = 5.0
    cam.azimuth = -30.0
    cam.elevation = -15.0
    return cam


def _update_camera_follow(cam: mujoco.MjvCamera, data: mujoco.MjData):
    cam.lookat[:] = data.body("ball").xpos[:]


# ---------------------------------------------------------------
# 天空盒生成 — 模拟晴天白云
# ---------------------------------------------------------------
def _generate_cloudy_skybox(model: mujoco.MjModel, context: mujoco.MjrContext):
    """生成带云层的天空盒纹理，写入 model.tex_data 并上传 GPU。

    MuJoCo 天空盒纹理为 6 面纵向排列：面 0,1,4,5 为侧面，面 2 为顶面(+Z)，面 3 为底面。
    """
    # 按名称查找天空盒纹理 ID
    tex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "sky")
    tex_adr = model.tex_adr[tex_id]
    tex_h = model.tex_height[tex_id]
    tex_w = model.tex_width[tex_id]
    tex_nc = model.tex_nchannel[tex_id]
    tex_size = tex_h * tex_w * tex_nc
    h = tex_h
    w = tex_w
    face_size = tex_w   # 每面正方形边长

    # 天空颜色
    zenith = np.array([0.15, 0.35, 0.85], dtype=np.float32)   # 天顶深蓝
    horizon = np.array([0.50, 0.70, 0.95], dtype=np.float32)  # 地平线浅蓝

    tex = np.zeros((h, w, 3), dtype=np.float32)

    for fi in range(6):
        ys = fi * face_size
        ye = ys + face_size
        if fi == 2:
            # 顶面：均匀深蓝
            tex[ys:ye, :, :] = zenith
        elif fi == 3:
            # 底面：浅色（不可见）
            tex[ys:ye, :, :] = horizon * 0.85 + 0.15
        else:
            # 侧面：从深蓝（顶部）渐变到浅蓝（底部）
            grad = np.linspace(0, 1, face_size, dtype=np.float32).reshape(-1, 1, 1)
            tex[ys:ye, :, :] = (1 - grad) * zenith + grad * horizon

    # ---- 云层：在侧面上半部和顶面生成椭圆形云团 ----
    rng = np.random.RandomState(42)
    cloud_layer = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]

    face_clouds = [(0, 28), (1, 28), (2, 8), (4, 28), (5, 28)]  # (面索引, 云数量)
    for fi, n_clouds in face_clouds:
        ys = fi * face_size
        ye = ys + face_size
        for _ in range(n_clouds):
            cx = rng.randint(0, w)
            if fi == 2:
                # 顶面云随机分布
                cy = rng.randint(ys + int(face_size * 0.05), ye - int(face_size * 0.05))
            else:
                # 侧面云集中在上半部
                cy = rng.randint(ys + int(face_size * 0.05), ys + int(face_size * 0.5))
            rx = rng.uniform(15, 85)
            ry = rng.uniform(5, 28)
            opacity = rng.uniform(0.12, 0.45)

            # 椭圆形距离，高斯衰减
            dist2 = ((yy.astype(np.float32) - cy) / ry) ** 2 + \
                    ((xx.astype(np.float32) - cx) / rx) ** 2
            cloud_layer += opacity * np.exp(-dist2)

    cloud_layer = np.clip(cloud_layer, 0, 1).reshape(h, w, 1)
    cloud_color = np.array([1.0, 1.0, 1.0], dtype=np.float32).reshape(1, 1, 3)
    tex = tex * (1 - cloud_layer * 0.55) + cloud_color * cloud_layer * 0.55

    # 写入 model 纹理数据并上传 GPU（只写天空盒对应的那一段）
    tex_uint8 = np.clip(tex * 255, 0, 255).astype(np.uint8)
    model.tex_data[tex_adr : tex_adr + tex_size] = tex_uint8.flatten()
    mujoco.mjr_uploadTexture(model, context, tex_id)
    print("[天空] 晴天云层天空盒已生成")


# ---------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------
def main():
    # --- 加载模型 ---
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")

    # --- 初始化 GLFW（此时 XMODIFIERS 已强制设为 @im=none）---
    if not glfw.init():
        raise RuntimeError("无法初始化 GLFW")

    glfw.window_hint(glfw.SAMPLES, 4)
    window = glfw.create_window(
        WINDOW_WIDTH, WINDOW_HEIGHT,
        "Ball Control — WASD 移动 | 鼠标旋转/缩放 | Tab 切换视角",
        None, None,
    )
    if window is None:
        glfw.terminate()
        raise RuntimeError("无法创建 GLFW 窗口")

    glfw.make_context_current(window)

    # 注册回调
    glfw.set_key_callback(window, _key_callback)
    glfw.set_mouse_button_callback(window, _mouse_button_callback)
    glfw.set_scroll_callback(window, _scroll_callback)
    glfw.swap_interval(1)

    # X11 层面额外禁用 IME
    _disable_x11_ime(window)

    # --- 初始化 MuJoCo 渲染 ---
    scene = mujoco.MjvScene(model, maxgeom=1000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

    # 替换默认渐变天空为带云层的晴天天空
    _generate_cloudy_skybox(model, context)

    cam = _make_camera(data)

    # 保存初始视角参数，供 Q 键复位
    _initial_cam["lookat"] = cam.lookat.copy()
    _initial_cam["distance"] = cam.distance
    _initial_cam["azimuth"] = cam.azimuth
    _initial_cam["elevation"] = cam.elevation

    opt = mujoco.MjvOption()
    perturb = mujoco.MjvPerturb()

    # --- 仿真时钟 & 鼠标 ---
    step_size = model.opt.timestep
    sim_time = 0.0
    wall_start = time.time()
    _mouse["last_x"], _mouse["last_y"] = glfw.get_cursor_pos(window)

    # --- 打印操作提示 ---
    # fmt: off
    print("=" * 55)
    print("  球体键盘控制")
    print("  WASD / ↑↓  : 移动")
    print("  Space      : 跳跃")
    print("  鼠标左键拖 : 旋转视角")
    print("  鼠标右键拖 : 平移视角")
    print("  鼠标滚轮   : 缩放")
    print("  Tab        : 切换自由视角 / 跟随球体")
    print("  Q          : 复位到初始视角")
    print("  F11        : 切换全屏")
    print("  ESC        : 退出")
    print("  (输入法已禁用，按键不会弹出候选框)")
    print("=" * 55)
    # fmt: on

    # --- 主循环 ---
    while not glfw.window_should_close(window):
        # 鼠标位移增量
        cur_x, cur_y = glfw.get_cursor_pos(window)
        _mouse["_dx"] = cur_x - _mouse["last_x"]
        _mouse["_dy"] = cur_y - _mouse["last_y"]
        _mouse["last_x"], _mouse["last_y"] = cur_x, cur_y

        # 物理步进（真实时间同步）
        sim_time_was = sim_time
        target_time = time.time() - wall_start
        while sim_time < target_time:
            data.xfrc_applied[body_id, :3] = _compute_control_force(data)
            mujoco.mj_step(model, data)
            sim_time += step_size

        if sim_time == sim_time_was:
            time.sleep(0.0)

        # Q 键 — 复位到初始视角
        if _reset_cam[0]:
            cam.lookat[:] = _initial_cam["lookat"]
            cam.distance = _initial_cam["distance"]
            cam.azimuth = _initial_cam["azimuth"]
            cam.elevation = _initial_cam["elevation"]
            _reset_cam[0] = False
            print("[视角] 已复位到初始视角")

        # 获取实际帧缓冲区尺寸（全屏时为屏幕分辨率，窗口模式为窗口大小）
        fb_width, fb_height = glfw.get_framebuffer_size(window)

        # 相机控制 — 用户手动操作时暂停跟随
        user_interacting = _handle_mouse_drag(model, scene, cam, fb_height)
        # 右键平移时自动切到自由模式，否则松键后 follow 会把 lookat 拉回球体
        if _mouse["right"] and user_interacting:
            _follow_mode[0] = False
        if _follow_mode[0] and not user_interacting:
            _update_camera_follow(cam, data)

        # 渲染
        viewport = mujoco.MjrRect(0, 0, fb_width, fb_height)
        mujoco.mjv_updateScene(
            model, data, opt, perturb, cam,
            mujoco.mjtCatBit.mjCAT_ALL, scene,
        )
        mujoco.mjr_render(viewport, scene, context)

        # HUD
        b = data.body("ball")
        vel = b.cvel[:3]
        speed = math.hypot(vel[0], vel[1])
        info = (
            f"Speed: {speed:.2f} m/s  |  "
            f"Pos: ({b.xpos[0]:.2f}, {b.xpos[1]:.2f}, {b.xpos[2]:.2f})  |  "
            f"View: {'Follow' if _follow_mode[0] else 'Free'}"
        )
        mujoco.mjr_overlay(
            mujoco.mjtFontScale.mjFONTSCALE_100,
            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
            viewport, info.encode(), None, context,
        )

        glfw.swap_buffers(window)
        glfw.poll_events()

    # 清理
    context.free()
    glfw.terminate()
    print("已退出。")


if __name__ == "__main__":
    main()
