from PIL import Image
import numpy as np
import os

def process_image(file_path):
    if not os.path.exists(file_path):
        print(f"错误: 找不到文件 {file_path}")
        return

    # 1. 打开图片并确保转换为 RGB 模式
    img = Image.open(file_path).convert('RGB')
    width, height = img.size

    # 2. 获取像素数据
    # getdata() 返回一个包含 (R, G, B) 元组的序列
    pixels = list(img.getdata())

    # 3. 分离 R, G, B 通道数据
    r_channel = [p[0] for p in pixels]
    g_channel = [p[1] for p in pixels]
    b_channel = [p[2] for p in pixels]

    # 4. 按照格式输出
    # 格式：
    # width height
    # R1 R2 R3 ...
    # G1 G2 G3 ...
    # B1 B2 B3 ...
    
    # print(f"{width} {height}")
    
    # 将列表转换为空格分隔的字符串
    # print(" ".join(map(str, r_channel)))
    # print(" ".join(map(str, g_channel)))
    # print(" ".join(map(str, b_channel)))

    # 如果你想保存到文本文件，可以取消下面代码的注释：
    with open("output.txt", "w") as f:
        f.write(f"{width} {height}\n")
        f.write(" ".join(map(str, r_channel)) + "\n")
        f.write(" ".join(map(str, g_channel)) + "\n")
        f.write(" ".join(map(str, b_channel)) + "\n")
    print("\n数据已保存到 output.txt")

def text_to_image_fast(input_file, output_image):
    # 1. 使用 numpy 直接加载数据，效率极高
    data = np.fromfile(input_file, sep=' ', dtype=int)
    
    # 2. 提取头两个数值作为宽高
    width, height = data[0], data[1]
    
    # 3. 提取像素部分并重塑形状为 (height, width)
    # 注意：在 numpy 中，通常是 (行, 列) 即 (height, width)
    pixels = data[2:].reshape((height, width)).astype(np.uint8)
    
    # 4. 从数组生成图片并保存
    img = Image.fromarray(pixels)
    img.save(output_image)
    print(f"高效恢复完成：{output_image}")

if __name__ == "__main__":
    process_image("example.jpg")
    text_to_image_fast("process.txt", "restored_fast.png")