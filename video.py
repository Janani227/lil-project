import cv2
import numpy as np

# Function to calculate the Dark Channel
def dark_channel(image, window_size=15):
    min_channel = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window_size, window_size))
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel

# Estimate atmospheric light
def estimate_atmospheric_light(image, dark_channel):
    h, w = image.shape[:2]
    num_pixels = max(h * w // 1000, 1)
    dark_vec = dark_channel.reshape(h * w)
    img_vec = image.reshape(h * w, 3)

    indices = np.argsort(dark_vec)[-num_pixels:]
    atmo_light = np.mean(img_vec[indices], axis=0)
    return atmo_light

# Estimate transmission map
def estimate_transmission(image, atmospheric_light, omega=0.95):
    norm_image = image / atmospheric_light
    transmission = 1 - omega * dark_channel(norm_image, window_size=15)
    return np.clip(transmission, 0.1, 1)

# Restore the scene radiance
def recover_scene(image, transmission, atmospheric_light, t0=0.1):
    transmission = np.maximum(transmission, t0)
    J = (image - atmospheric_light) / transmission[:, :, None] + atmospheric_light
    return np.clip(J, 0, 255).astype(np.uint8)

# Dehaze and display side-by-side video
def dehaze_video(input_path):
    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        print(f"Error: Could not open video file at {input_path}")
        return

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Resize for side-by-side display
    resized_width = width // 2

    print(f"Video loaded successfully: {width}x{height} at {fps} FPS")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video or error reading frame.")
            break

        frame = frame.astype(np.float32)

        # Apply dehazing
        dark = dark_channel(frame)
        atmospheric_light = estimate_atmospheric_light(frame, dark)
        transmission = estimate_transmission(frame, atmospheric_light)
        dehazed_frame = recover_scene(frame, transmission, atmospheric_light)

        # Resize for side-by-side view
        frame_resized = cv2.resize(frame.astype(np.uint8), (resized_width, height))
        dehazed_resized = cv2.resize(dehazed_frame, (resized_width, height))

        # Combine original and dehazed videos
        combined_frame = np.hstack((frame_resized, dehazed_resized))

        # Show the side-by-side video
        cv2.imshow('Original (Left) | Dehazed (Right)', combined_frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Video display closed. Exiting...")

# Run the dehazing process
if __name__ == "__main__":
    input_video = input("Enter the path to the hazy video file: ")
    dehaze_video(input_video)

