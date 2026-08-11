import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import warnings
import random

warnings.filterwarnings('ignore')

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("🔬 模型检测系统 - 100张图片抽样评估")
print("=" * 60)

# ============ 配置 ============
class Config:
    DATA_DIR = 'SARS-CoV'
    COVID_DIR = os.path.join(DATA_DIR, 'COVID')
    NON_COVID_DIR = os.path.join(DATA_DIR, 'non-COVID')
    IMG_HEIGHT = 224
    IMG_WIDTH = 224
    BATCH_SIZE = 16  # 批量预测用小一点
    MODEL_PATH = 'models_pytorch/best_model.pth'  # 使用训练好的最佳模型


config = Config()

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n使用设备: {device}")


# ============ 1. 自定义数据集 ============
class COVIDDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = {'non-COVID': 0, 'COVID': 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['path']
        label = row['label']

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        label_idx = self.class_to_idx[label]
        return image, label_idx, img_path  # 返回图片路径用于显示


# ============ 2. 加载模型 ============
def load_model(model_path, device):
    """加载训练好的模型"""
    print(f"\n加载模型: {model_path}")

    # 构建模型结构（与训练时一致）
    base_model = models.resnet50(weights=None)
    in_features = base_model.fc.in_features
    base_model.fc = nn.Identity()

    classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(0.3),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, 1)
    )

    class CustomModel(nn.Module):
        def __init__(self, backbone, classifier):
            super(CustomModel, self).__init__()
            self.backbone = backbone
            self.classifier = classifier

        def forward(self, x):
            features = self.backbone(x)
            return self.classifier(features)

    model = CustomModel(base_model, classifier)

    # 加载权重
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"✅ 模型加载成功 (验证准确率: {checkpoint.get('val_acc', 0)*100:.2f}%)")
    return model


# ============ 3. 加载和抽样数据 ============
def load_and_sample_data(config, num_samples_per_class=50):
    """从数据集中随机抽样"""
    print(f"\n从数据集中随机抽取 {num_samples_per_class*2} 张图片...")

    # 收集所有图片
    covid_images = list(Path(config.COVID_DIR).glob('*.png')) + \
                   list(Path(config.COVID_DIR).glob('*.jpg')) + \
                   list(Path(config.COVID_DIR).glob('*.jpeg'))
    non_covid_images = list(Path(config.NON_COVID_DIR).glob('*.png')) + \
                       list(Path(config.NON_COVID_DIR).glob('*.jpg')) + \
                       list(Path(config.NON_COVID_DIR).glob('*.jpeg'))

    # 随机抽样（固定种子保证可重复）
    random.seed(42)
    sampled_covid = random.sample(covid_images, min(num_samples_per_class, len(covid_images)))
    sampled_non_covid = random.sample(non_covid_images, min(num_samples_per_class, len(non_covid_images)))

    print(f"  COVID: {len(sampled_covid)} 张")
    print(f"  non-COVID: {len(sampled_non_covid)} 张")

    # 创建DataFrame
    df_covid = pd.DataFrame({
        'path': [str(p) for p in sampled_covid],
        'label': 'COVID'
    })
    df_non_covid = pd.DataFrame({
        'path': [str(p) for p in sampled_non_covid],
        'label': 'non-COVID'
    })

    df_all = pd.concat([df_covid, df_non_covid], ignore_index=True)
    df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)

    return df_all


# ============ 4. 预测函数 ============
def predict_batch(model, dataloader, device):
    """批量预测"""
    model.eval()

    results = []
    all_preds = []
    all_probs = []
    all_labels = []
    all_paths = []

    with torch.no_grad():
        for inputs, labels, paths in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            preds = (probs > 0.5).astype(int)

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_paths.extend(paths)

    return np.array(all_labels), np.array(all_preds), np.array(all_probs), all_paths


# ============ 5. 可视化结果 ============
def visualize_results(df, y_true, y_pred, y_prob, paths, save_dir='results_pytorch'):
    """可视化检测结果"""
    os.makedirs(save_dir, exist_ok=True)

    # 5.1 计算指标
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("\n" + "=" * 60)
    print("📊 100张图片检测结果")
    print("=" * 60)
    print(f"总样本数: {len(y_true)}")
    print(f"准确率 (Accuracy):  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"精确率 (Precision): {precision:.4f} ({precision*100:.2f}%)")
    print(f"召回率 (Recall):    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1分数 (F1-Score):  {f1:.4f} ({f1*100:.2f}%)")

    # 5.2 分类报告
    print("\n分类报告:")
    print(classification_report(y_true, y_pred, target_names=['non-COVID', 'COVID']))

    # 5.3 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['non-COVID', 'COVID'],
                yticklabels=['non-COVID', 'COVID'])
    plt.title(f'混淆矩阵 (n={len(y_true)})', fontsize=14)
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'detection_confusion_matrix.png'), dpi=150)
    plt.show()

    # 5.4 创建结果DataFrame
    results_df = pd.DataFrame({
        '图片名': [os.path.basename(p) for p in paths],
        '真实标签': ['COVID' if l == 1 else 'non-COVID' for l in y_true],
        '预测标签': ['COVID' if p == 1 else 'non-COVID' for p in y_pred],
        '置信度(%)': [f"{prob*100:.2f}" for prob in y_prob],
        '是否正确': ['✅' if y_true[i] == y_pred[i] else '❌' for i in range(len(y_true))]
    })
    results_df.to_csv(os.path.join(save_dir, 'detection_results_100.csv'), index=False, encoding='utf-8-sig')
    print(f"\n✅ 详细结果已保存: {os.path.join(save_dir, 'detection_results_100.csv')}")

    # 5.5 显示详细表格（前20行）
    print("\n📋 检测结果明细 (前20行):")
    print(results_df.head(20).to_string(index=False))

    # 5.6 可视化预测样例（4行×4列，显示16张）
    print("\n生成预测样例图...")
    num_samples = min(16, len(paths))
    # 选择正确和错误的样本各一半
    correct_indices = [i for i in range(len(y_true)) if y_true[i] == y_pred[i]]
    incorrect_indices = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]

    selected_indices = []
    # 选8个正确的
    if len(correct_indices) >= 8:
        selected_indices.extend(random.sample(correct_indices, 8))
    else:
        selected_indices.extend(correct_indices)
    # 选8个错误的（如果有）
    if len(incorrect_indices) >= 8:
        selected_indices.extend(random.sample(incorrect_indices, 8))
    else:
        selected_indices.extend(incorrect_indices)

    # 如果不够16个，补充正确的
    while len(selected_indices) < 16:
        extra = random.choice([i for i in range(len(y_true)) if i not in selected_indices])
        selected_indices.append(extra)

    random.shuffle(selected_indices)

    cols = 4
    rows = 4
    fig, axes = plt.subplots(rows, cols, figsize=(16, 16))

    for i, idx in enumerate(selected_indices[:16]):
        row = i // cols
        col = i % cols

        # 加载图片
        img = Image.open(paths[idx])
        axes[row, col].imshow(img)
        axes[row, col].axis('off')

        # 设置标题
        true_label = 'COVID' if y_true[idx] == 1 else 'non-COVID'
        pred_label = 'COVID' if y_pred[idx] == 1 else 'non-COVID'
        confidence = y_prob[idx] * 100 if y_pred[idx] == 1 else (1 - y_prob[idx]) * 100
        is_correct = y_true[idx] == y_pred[idx]

        color = 'green' if is_correct else 'red'
        axes[row, col].set_title(
            f"真实: {true_label}\n预测: {pred_label}\n置信度: {confidence:.1f}%",
            color=color, fontsize=10
        )

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'detection_samples.png'), dpi=150)
    plt.show()

    # 5.7 置信度分布
    plt.figure(figsize=(10, 6))
    correct_conf = [y_prob[i]*100 if y_pred[i]==1 else (1-y_prob[i])*100
                    for i in range(len(y_true)) if y_true[i] == y_pred[i]]
    incorrect_conf = [y_prob[i]*100 if y_pred[i]==1 else (1-y_prob[i])*100
                      for i in range(len(y_true)) if y_true[i] != y_pred[i]]

    plt.hist(correct_conf, bins=10, alpha=0.7, label=f'正确预测 (n={len(correct_conf)})',
             color='green', edgecolor='black')
    plt.hist(incorrect_conf, bins=10, alpha=0.7, label=f'错误预测 (n={len(incorrect_conf)})',
             color='red', edgecolor='black')
    plt.xlabel('置信度 (%)', fontsize=12)
    plt.ylabel('样本数量', fontsize=12)
    plt.title('预测置信度分布', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'detection_confidence_distribution.png'), dpi=150)
    plt.show()

    # 5.8 错误分析
    if len(incorrect_indices) > 0:
        print("\n❌ 错误预测详情:")
        error_df = results_df.iloc[incorrect_indices]
        print(error_df.to_string(index=False))

    return results_df


# ============ 6. 主函数 ============
def main():
    """主函数"""
    # 1. 检查模型文件
    if not os.path.exists(config.MODEL_PATH):
        print(f"❌ 错误: 找不到模型文件 {config.MODEL_PATH}")
        print("请确保已运行训练代码生成了模型")
        return

    # 2. 加载模型
    model = load_model(config.MODEL_PATH, device)

    # 3. 抽样数据
    df_sample = load_and_sample_data(config, num_samples_per_class=50)

    # 4. 创建数据加载器
    transform = transforms.Compose([
        transforms.Resize((config.IMG_HEIGHT, config.IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    dataset = COVIDDataset(df_sample, transform=transform)
    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    # 5. 预测
    print("\n开始预测...")
    y_true, y_pred, y_prob, paths = predict_batch(model, dataloader, device)

    # 6. 可视化结果
    results_df = visualize_results(df_sample, y_true, y_pred, y_prob, paths)

    print("\n" + "=" * 60)
    print("✅ 检测完成！")
    print("=" * 60)
    print(f"生成的文件:")
    print(f"  1. results_pytorch/detection_results_100.csv - 详细结果")
    print(f"  2. results_pytorch/detection_confusion_matrix.png - 混淆矩阵")
    print(f"  3. results_pytorch/detection_samples.png - 预测样例图")
    print(f"  4. results_pytorch/detection_confidence_distribution.png - 置信度分布")


# 运行
if __name__ == "__main__":
    main()