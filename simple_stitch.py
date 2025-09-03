import cv2
import numpy as np
import os
from glob import glob

def read_images(image_paths):
    images = [cv2.imread(p) for p in image_paths]
    gray_images = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in images]
    return images, gray_images

def compute_homographies(gray_images):
    sift = cv2.SIFT_create()
    homographies = [np.eye(3)]

    for i in range(1, len(gray_images)):
        kp1, des1 = sift.detectAndCompute(gray_images[i-1], None)
        kp2, des2 = sift.detectAndCompute(gray_images[i], None)

        matcher = cv2.BFMatcher()
        matches = matcher.knnMatch(des1, des2, k=2)

        good_matches = []
        for m, n in matches:
            if m.distance < 0.8 * n.distance:
                good_matches.append(m)

        if len(good_matches) < 4:
            print(f"图像{i}与图像{i+1}匹配点不足，跳过")
            homographies.append(homographies[i-1])
            continue

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

        H, _ = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        H_total = homographies[i-1] @ H
        homographies.append(H_total)

    return homographies

def compute_canvas_size(images, homographies):
    all_corners = []

    for i, img in enumerate(images):
        h, w = img.shape[:2]
        corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        warped = cv2.perspectiveTransform(corners, homographies[i])
        all_corners.append(warped)

    all_pts = np.vstack(all_corners).reshape(-1,2)
    x_min, y_min = np.min(all_pts, axis=0)
    x_max, y_max = np.max(all_pts, axis=0)

    buffer_x = 0.1 * (x_max - x_min)
    buffer_y = 0.1 * (y_max - y_min)

    return int(x_min - buffer_x), int(x_max + buffer_x), int(y_min - buffer_y), int(y_max + buffer_y)

def blend_images(images, homographies, bounds):
    x_min, x_max, y_min, y_max = bounds
    width, height = x_max - x_min, y_max - y_min
    panorama = np.zeros((height, width, 3), dtype=np.float32)
    weight_map = np.zeros((height, width), dtype=np.float32)

    for i, img in enumerate(images):
        H = homographies[i].copy()
        H[0,2] += -x_min
        H[1,2] += -y_min

        warped = cv2.warpPerspective(img, H, (width, height)).astype(np.float32) / 255.0
        mask = cv2.warpPerspective(np.ones(img.shape[:2], dtype=np.float32), H, (width, height))

        for c in range(3):
            panorama[:,:,c] += warped[:,:,c] * mask
        weight_map += mask

    weight_map[weight_map == 0] = 1.0
    for c in range(3):
        panorama[:,:,c] /= weight_map

    return (panorama * 255).astype(np.uint8)

def stitch_simple_images(image_folder, output_path="simple_stitched_result.jpg"):
    image_paths = sorted(glob(os.path.join(image_folder, 'S*.jpg')))
    if not image_paths:
        raise FileNotFoundError("未找到 S 开头的图像文件")

    images, gray_images = read_images(image_paths)
    Hs = compute_homographies(gray_images)
    bounds = compute_canvas_size(images, Hs)
    result = blend_images(images, Hs, bounds)
    cv2.imwrite(output_path, result)
    print(f"拼接完成，图像保存至：{output_path}")
    return result

# 示例调用方式（实际使用时替换为你的路径）
# result = stitch_simple_images("C:/路径/到/你的/Simple/")
