import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import seaborn as sns

def plot_char_distribution(dist_df, save_path="char_distribution.png"):
    # dist_df: DataFrame như bạn in ở trên, index là ký tự, cột là vị trí (0-9)
    plt.figure(figsize=(12, 8))
    sns.heatmap(dist_df, annot=True, fmt="d", cmap="YlGnBu")
    plt.title("Phân bố ký tự tại từng vị trí (biển số dài 10)")
    plt.xlabel("Vị trí ký tự (0-9)")
    plt.ylabel("Ký tự")
    plt.tight_layout()
    # Lưu ảnh
    plt.savefig(save_path, dpi=300)  # dpi=300 để ảnh nét hơn
    plt.close()
    
def analyze_license_plate_data(txt_path, save_path="char_distribution.png"):
    # Đọc file txt
    df = pd.read_csv(txt_path, sep="\t", header=None, names=["file_name", "label"])
    
    # 1. Đếm số lượng ảnh cho mỗi biển số
    label_counts = df["label"].value_counts()
    # 2. Phân tích phân bố ký tự ở mỗi vị trí (chỉ xét biển số dài 10)
    df_len10 = df["label"]
    position_counters = {}
    for plate in df_len10:
        for idx, chars in enumerate(plate):
            if idx in position_counters:
                position_counters[idx].append(chars)
            else:
                position_counters[idx] = [chars]
    for pos in position_counters:
        position_counters[pos] = Counter(position_counters[pos])
    # Chuyển sang DataFrame cho dễ vẽ
    dist_df = pd.DataFrame(position_counters)
    dist_df = dist_df.fillna(0).astype(int)  # thay NaN bằng 0
    print("\n=== Phân bố ký tự tại từng vị trí (biển số dài 10) ===")
    # 3. Vẽ biểu đồ phân bố ký tự ở mỗi vị trí
    plot_char_distribution(dist_df, save_path)

# # Gọi hàm
# analyze_license_plate_data("D:/Work/lehoan/Datasets/Plate_fake_new/labels.txt")
