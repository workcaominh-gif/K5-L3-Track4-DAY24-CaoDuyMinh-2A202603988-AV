"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    q = sigma_a ** 2
    Q = np.zeros((4, 4))
    for a in (0, 1):
        Q[a, a] = q * dt ** 4 / 4
        Q[a, a + 2] = Q[a + 2, a] = q * dt ** 3 / 2
        Q[a + 2, a + 2] = q * dt ** 2
    return Q
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x4 = np.asarray(x4, float)
    ex, ey, eyaw, evx, evy = (float(v) for v in ego)
    dx, dy = x4[0] - ex, x4[1] - ey
    r = max(math.hypot(dx, dy), 1e-9)
    bearing = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    rr = ((x4[2] - evx) * dx + (x4[3] - evy) * dy) / r
    return np.array([r, bearing, rr])[:m]
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x4 = np.asarray(x4, float)
    ex, ey, eyaw, evx, evy = (float(v) for v in ego)
    dx, dy = x4[0] - ex, x4[1] - ey
    r = max(math.hypot(dx, dy), 1e-9)
    r2 = r * r
    rr = ((x4[2] - evx) * dx + (x4[3] - evy) * dy) / r
    H = np.zeros((3, 4))
    H[0, 0], H[0, 1] = dx / r, dy / r
    H[1, 0], H[1, 1] = -dy / r2, dx / r2
    H[2, 0] = ((x4[2] - evx) - rr * dx / r) / r
    H[2, 1] = ((x4[3] - evy) - rr * dy / r) / r
    H[2, 2], H[2, 3] = dx / r, dy / r
    return H[:m]
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x = np.asarray(x, float)
    P = np.asarray(P, float)
    z = np.asarray(z, float)
    z_hat = np.asarray(z_hat, float)
    H = np.asarray(H, float)
    R = np.asarray(R, float)
    nu = z - z_hat
    if angle_index is not None:
        nu[angle_index] = wrap_angle(nu[angle_index])
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T          # K = P Hᵀ S⁻¹ (S đối xứng)
    x_new = x + K @ nu
    A = np.eye(len(x)) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, float)
    return float(nu @ np.linalg.solve(np.asarray(S, float), nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    v = np.asarray(nis, float).ravel()
    v = v[np.isfinite(v)]
    lo, hi = chi2_ppf(alpha / 2, dof), chi2_ppf(1 - alpha / 2, dof)
    n = int(len(v))
    mean = float(v.mean()) if n else float("nan")
    inside = float(np.mean((v >= lo) & (v <= hi))) if n else float("nan")
    return {"mean": mean, "mean_per_dof": mean / dof if n else float("nan"),
            "lo": float(lo), "hi": float(hi), "frac_inside": inside, "n": n}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    e = np.asarray(nu, float).ravel()
    e = e[np.isfinite(e)]
    n = len(e)
    e = e - e.mean() if n else e
    den = float(e @ e)
    rho = np.zeros(max_lag)
    if n > 1 and den > 0:
        for k in range(1, max_lag + 1):
            if k < n:
                rho[k - 1] = float(e[:n - k] @ e[k:]) / den
    bound = 1.96 / math.sqrt(max(n, 1))
    n_outside = int(np.sum(np.abs(rho) > bound))
    return {"rho": rho, "bound": bound, "n_outside": n_outside,
            "white": bool(n_outside < math.ceil(0.2 * max_lag))}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    cost = np.asarray(cost, float)
    n_t, n_m = cost.shape
    if n_t == 0 or n_m == 0:
        return [], list(range(n_t)), list(range(n_m))
    ok = np.isfinite(cost) & (cost <= gate)
    # Ô ngoài gate nhận giá "cấm" lớn hơn mọi tổng hợp lệ có thể, nên Hungarian ưu tiên ghép tối đa
    # số cặp trong gate rồi mới cực tiểu hoá tổng chi phí; cặp bị cấm được loại ở bước sau.
    big = (min(n_t, n_m) * max(float(gate), 1.0) + 1.0) * 10.0
    work = np.where(ok, cost, big)
    rows, cols = hungarian_numpy(work)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if ok[i, j]]
    mt = {i for i, _ in pairs}
    mm = {j for _, j in pairs}
    return pairs, [i for i in range(n_t) if i not in mt], [j for j in range(n_m) if j not in mm]
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    taus = np.arange(0.0, 0.6 + 1e-9, 0.05) if taus is None else np.asarray(taus, float)
    score = np.full(len(taus), np.inf)
    for i, tau in enumerate(taus):
        v = np.asarray(run(float(tau)), float).ravel()
        v = v[np.isfinite(v)]
        if len(v):
            score[i] = float(v.mean())
    k = int(np.argmin(score))
    tau_hat = float(taus[k])
    if 0 < k < len(taus) - 1 and np.all(np.isfinite(score[k - 1:k + 2])):
        a, b, c = score[k - 1], score[k], score[k + 1]
        den = a - 2 * b + c
        if den > 0:
            h = float(taus[k + 1] - taus[k])
            tau_hat = float(taus[k] + np.clip(0.5 * h * (a - c) / den, -h, h))
    return {"tau": tau_hat, "taus": taus, "score": score}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    t = np.asarray(times, float)[:, None]
    return x4[:2][None, :] + t * x4[2:4][None, :]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    v = np.asarray(vel_hist, float).reshape(-1, 2)
    n = int(round(window / dt))
    if n < 1 or len(v) < n + 1:
        return 0.0
    v1, v0 = v[-1], v[-1 - n]
    if math.hypot(*v1) < 1.0 or math.hypot(*v0) < 1.0:
        return 0.0
    dyaw = float(wrap_angle(math.atan2(v1[1], v1[0]) - math.atan2(v0[1], v0[0])))
    return dyaw / (n * dt)
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    speed = math.hypot(x4[2], x4[3])
    yaw0 = math.atan2(x4[3], x4[2])
    out = np.zeros((len(times), 2))
    for i, T in enumerate(np.asarray(times, float)):
        n = max(int(math.ceil(T / 0.05 - 1e-9)), 1)
        h = T / n
        tm = (np.arange(n) + 0.5) * h   # điểm giữa
        dyaw = omega * tm if math.isinf(tau) else omega * tau * (1.0 - np.exp(-tm / tau))
        yaw = yaw0 + dyaw
        out[i] = x4[:2] + speed * h * np.array([np.cos(yaw).sum(), np.sin(yaw).sum()])
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x4 = np.asarray(x4, float)
    t = np.asarray(times, float)
    s0, d0, ryaw = (float(np.asarray(v)) for v in road.project(x4[0], x4[1]))
    c, sn = math.cos(ryaw), math.sin(ryaw)
    vs = x4[2] * c + x4[3] * sn
    vd = -x4[2] * sn + x4[3] * c
    lane = int(road.lane_index(d0))

    def trajectory(target_lane, T):
        d_goal = float(road.lane_d(target_lane))
        u = np.minimum(t / T, 1.0)
        d_t = d0 + (d_goal - d0) * u ** 3 * (10 - 15 * u + 6 * u ** 2)
        x, y, _ = road.to_xy(s0 + vs * t, d_t)
        return np.stack([x, y], axis=1)

    keep = trajectory(lane, 2.0)
    modes = np.stack([keep, trajectory(lane + 1, t_change), trajectory(lane - 1, t_change)])
    exists = np.array([True, lane + 1 < road.lanes, lane - 1 >= 0])
    for m in (1, 2):
        if not exists[m]:
            modes[m] = keep
    lik = np.exp(-0.5 * ((vd - np.array([0.0, v_lat, -v_lat])) / sigma_vd) ** 2)
    w = np.asarray(prior, float) * lik * exists
    if w.sum() <= 0:
        w = np.array([1.0, 0.0, 0.0])
    return modes, w / w.sum()
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes = np.asarray(modes, float)
    prob = np.asarray(prob, float)
    err = np.linalg.norm(modes[:, -1, :] - np.asarray(gt, float)[-1][None, :], axis=1)
    best = int(np.argmin(err))
    min_fde = float(err[best])
    return {"min_fde": min_fde, "best": best, "brier_min_fde": min_fde + float((1.0 - prob[best]) ** 2)}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    min_n = 10          # cần tối thiểu ngần ấy mẫu sau onset ứng viên
    gap_s = 1.0         # khoảng trống dài hơn ngưỡng này là dropout
    thr = 150.0         # ngưỡng báo động giả của thống kê GLR (chọn trên seed tuning, xem báo cáo)
    keep_frac = 0.5     # giả thuyết đủ mạnh = điểm >= keep_frac * điểm cao nhất
    cands = []

    # (1) dropout: khoảng trống giữa hai time stamp liên tiếp của cùng một cảm biến
    t_all = np.asarray(meas.get("t", []), float)
    s_all = np.asarray(meas.get("sensor", []), int)
    for code in (0, 1, 2):
        ts = np.sort(t_all[s_all == code])
        if len(ts) < 2:
            continue
        gaps = np.diff(ts)
        long_gaps = np.flatnonzero(gaps > gap_s)
        if len(long_gaps):
            # onset = time stamp cuối cùng trước khoảng trống đầu tiên; điểm = khoảng trống dài nhất / ngưỡng
            cands.append({"sensor": names[code], "type": "dropout", "onset": float(ts[long_gaps[0]]),
                          "score": float(gaps.max() / gap_s), "code": code, "estimate": None})

    # (2) bias và latency: GLR quét onset trên tổng tích luỹ ngược của innovation chuẩn hoá
    for code in (0, 1, 2):
        r = rows.get(code) if rows else None
        if not r or len(r["t"]) < 2 * min_n:
            continue
        t = np.asarray(r["t"], float)
        nu, sd, g = (np.asarray(r[k], float) for k in ("nu", "sd", "g"))
        nn, gn = nu / sd, g / sd
        n = len(t)
        cnt = np.arange(n, 0, -1)
        suffix = lambda a: np.cumsum(a[::-1], axis=0)[::-1]
        ok = cnt >= min_n
        bias_stat = (suffix(nn) ** 2).sum(axis=1) / cnt
        a, b = suffix((gn * nn).sum(axis=1)), suffix((gn * gn).sum(axis=1))
        tau = a / np.maximum(b, 1e-12)
        lat_stat = a ** 2 / np.maximum(b, 1e-12)
        lat_ok = ok & (tau > 0.1) & (tau < 1.0)
        i_b = int(np.argmax(np.where(ok, bias_stat, -np.inf)))
        if bias_stat[i_b] > thr:
            sl = slice(i_b, None)
            bias = np.zeros(3)
            scale = 1.0
            if code == 2:      # camera: bias bearing cộng, range nhân theo tầm xa
                zr = np.asarray(r["z_hat"], float)[sl, 0]
                scale = 1.0 + float(np.sum(nu[sl, 0] * zr) / max(np.sum(zr * zr), 1e-12))
                bias[1] = float(nu[sl, 1].mean())
            else:
                m = nu.shape[1]
                bias[:min(m, 2)] = nu[sl, :2].mean(axis=0)
            cands.append({"sensor": names[code], "type": "bias", "onset": float(t[i_b]),
                          "score": float(bias_stat[i_b] / thr), "code": code,
                          "estimate": {"bias": bias, "scale": scale}})
        if lat_ok.any():
            i_l = int(np.argmax(np.where(lat_ok, lat_stat, -np.inf)))
            if lat_stat[i_l] > thr:
                cands.append({"sensor": names[code], "type": "latency", "onset": float(t[i_l]),
                              "score": float(lat_stat[i_l] / thr), "code": code, "estimate": float(tau[i_l])})

    if not cands:
        return {"sensor": None, "type": None, "onset": None, "score": 0.0, "code": None,
                "estimate": None, "candidates": []}
    # Mỗi cảm biến giữ một loại điểm cao nhất; cảm biến lành bị "vạ lây" qua track hợp nhất có thể có điểm
    # cao nhưng onset muộn hơn, nên trong các cảm biến đủ mạnh chọn onset sớm nhất.
    cands.sort(key=lambda c: -c["score"])
    best = {}
    for c in cands:
        best.setdefault(c["code"], c)
    strong = [c for c in best.values() if c["score"] >= keep_frac * cands[0]["score"]]
    top = min(strong, key=lambda c: (c["onset"], -c["score"]))
    ordered = [top] + [c for c in cands if c is not top]
    out = dict(top)
    out["candidates"] = ordered
    return out
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
    # END BONUS
