import cv2
import numpy as np

def dark_channel(image, window_size=15):
    min_channel = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window_size, window_size))
    return cv2.erode(min_channel, kernel)

def estimate_atmospheric_light(image, dark_channel):
    h, w = image.shape[:2]
    num_pixels = max(h * w // 1000, 1)
    dark_vec = dark_channel.reshape(h * w)
    img_vec = image.reshape(h * w, 3)
    indices = np.argsort(dark_vec)[-num_pixels:]
    return np.max(img_vec[indices], axis=0)

def estimate_transmission(image, atmospheric_light, omega=0.98, window_size=15):
    norm_image = image / (atmospheric_light + 1e-6)
    raw_transmission = 1 - omega * dark_channel(norm_image, window_size)
    return np.clip(raw_transmission, 0.1, 1.0)

def guided_filter(I, p, r, eps):
    mean_I = cv2.boxFilter(I, cv2.CV_64F, (r, r))
    mean_p = cv2.boxFilter(p, cv2.CV_64F, (r, r))
    corr_I = cv2.boxFilter(I * I, cv2.CV_64F, (r, r))
    corr_Ip = cv2.boxFilter(I * p, cv2.CV_64F, (r, r))
    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))
    return mean_a * I + mean_b

def refine_transmission(image, raw_transmission):
    gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    return guided_filter(gray, raw_transmission.astype(np.float64), r=60, eps=1e-3)

def unsharp_mask(image, strength=1.5, blur_size=(5, 5)):
    blurred = cv2.GaussianBlur(image, blur_size, 0)
    sharpened = cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)
    return sharpened

def recover_scene(image, transmission, atmospheric_light, t0=0.1):
    transmission = np.maximum(transmission, t0)
    J = (image - atmospheric_light) / transmission[:, :, None] + atmospheric_light
    J = np.clip(J, 0, 255)

    # Gamma correction
    gamma = 0.9
    J = ((J / 255.0) ** gamma) * 255
    J = J.astype(np.uint8)

    # New Filter: Apply Unsharp Masking to enhance detail
    sharpened = unsharp_mask(J)

    # Adjust brightness & contrast manually (increase contrast a bit)
    alpha = 1.2  # Contrast
    beta = 10    # Brightness
    adjusted = cv2.convertScaleAbs(sharpened, alpha=alpha, beta=beta)

    return adjusted

def dehaze_video():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        haze_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)

        dark = dark_channel(haze_rgb)
        atm_light = estimate_atmospheric_light(haze_rgb, dark)
        raw_trans = estimate_transmission(haze_rgb, atm_light)
        refined_trans = refine_transmission(haze_rgb, raw_trans)
        dehazed = recover_scene(haze_rgb, refined_trans, atm_light)

        # Convert for display
        display_frame = cv2.cvtColor(dehazed, cv2.COLOR_RGB2BGR)
        cv2.imshow("Original Hazy Video", frame)
        cv2.imshow("Filtered Dehazed Output", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    dehaze_video()
