import cv2
import turtle
import numpy as np
import os
import gc
import random
import time

# ============================
# AYARLAR
# ============================
SCREEN_WIDTH = 700
SCREEN_HEIGHT = 736
scale_factor = 0.7

# ============================
# TURTLE BAŞLAT
# ============================
turtle.setup(SCREEN_WIDTH, SCREEN_HEIGHT)
turtle.tracer(0)
turtle.bgcolor("white")


def quantize_colors(image, k=16):
    Z = image.reshape((-1, 3))
    Z = np.float32(Z)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    quantized_image = centers[labels.flatten()].reshape(image.shape)
    return quantized_image


def outline(image, scale_factor=1.0):
    src_image = cv2.imread(image)
    if src_image is None:
        raise FileNotFoundError(f"Could not load image file: {image}")

    # Ölçeklendir
    src_image = cv2.resize(src_image, (0, 0), fx=scale_factor, fy=scale_factor)

    gray = cv2.cvtColor(src_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    th3 = cv2.adaptiveThreshold(
        blurred, maxValue=255, adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY, blockSize=7, C=1
    )
    return th3, src_image


def draw_and_fill_areas(image, width, height, x, y):
    fill_turtle = turtle.Turtle()
    fill_turtle.speed(0)
    fill_turtle.hideturtle()

    quantized_image = quantize_colors(image, k=32)
    hsv = cv2.cvtColor(quantized_image, cv2.COLOR_BGR2HSV)

    unique_colors = np.unique(hsv.reshape(-1, 3), axis=0)

    for color in unique_colors:
        lower = color
        upper = color + 16

        mask = cv2.inRange(hsv, lower, upper)

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        rgb_color = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_HSV2RGB)[0][0]
        rgb_normalized = tuple(rgb_color.astype(float) / 255)

        for contour in contours:
            if len(contour) > 3:
                points = [(p[0][0] - width / 2 + x, -1 * (p[0][1] - height / 2 + y)) for p in contour]

                fill_turtle.penup()
                fill_turtle.goto(points[0])
                fill_turtle.color(rgb_normalized, rgb_normalized)
                fill_turtle.begin_fill()

                for px, py in points:
                    fill_turtle.goto(px, py)

                fill_turtle.end_fill()
                turtle.update()


def find_next_connected_point(current, positions, visited, max_distance=5):
    if not positions:
        return None

    current = np.array(current)
    pos_array = np.array(positions)
    distances = np.sqrt(np.sum((pos_array - current) ** 2, axis=1))
    close_points_idx = np.where(distances <= max_distance)[0]
    if len(close_points_idx) == 0:
        return None

    for idx in close_points_idx[np.argsort(distances[close_points_idx])]:
        point = tuple(pos_array[idx])
        if point not in visited:
            return positions[idx]

    return None


def draw_image(image, x, y):
    try:
        im = cv2.imread(image)
        if im is None:
            raise FileNotFoundError(f"Could not load image file: {image}")

        # Görseli yeniden boyutlandır
        im = cv2.resize(im, (0, 0), fx=scale_factor, fy=scale_factor)
        th3, color_image = outline(image, scale_factor=scale_factor)
        WIDTH = im.shape[1]
        HEIGHT = im.shape[0]

        draw_and_fill_areas(im, WIDTH, HEIGHT, x, y)

        iH, iW = np.where(th3 == [0])
        screen_x = iW - WIDTH / 2 + x
        screen_y = -1 * (iH - HEIGHT / 2 + y)
        positions = [list(pos) for pos in zip(screen_x, screen_y)]
        colors = [tuple(color_image[h, w][::-1] / 255) for h, w in zip(iH, iW)]
        position_colors = dict(zip(map(tuple, positions), colors))

        t = turtle.Turtle()
        t.speed(1)
        t.pensize(2)
        t.hideturtle()

        visited = set()
        while positions:
            t.penup()
            start = positions.pop(0)
            t.goto(start)
            t.pendown()

            current = start
            visited.add(tuple(current))

            while current:
                t.pencolor(position_colors[tuple(current)])
                next_point = find_next_connected_point(current, positions, visited)
                if next_point:
                    t.pensize(random.uniform(1, 3))
                    t.goto(next_point)
                    visited.add(tuple(next_point))
                    positions.remove(next_point)
                    current = next_point
                    time.sleep(0.005)
                else:
                    current = None

                if len(positions) % 50000 == 0:
                    turtle.update()

        turtle.update()

    except Exception as e:
        print(f"Error in draw_image: {e}")

    finally:
        gc.collect()


# ============================
# BAŞLAT
# ============================
script_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.expanduser("photo.jpg")

try:
    draw_image(image_path, 0, 0)
    turtle.done()
except KeyboardInterrupt:
    pass
finally:
    turtle.bye()
