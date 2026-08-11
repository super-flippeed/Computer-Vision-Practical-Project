import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import warnings
import time

warnings.filterwarnings('ignore')

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("环境信息")
print("=" * 60)
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA是否可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU型号: {torch.cuda.get_device_name(0)}")
    print(f"显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")


# ============ 配置参数 ============
class Config:
    # 数据路径
    DATA_DIR = 'SARS-CoV'
    COVID_DIR = os.path.join(DATA_DIR, 'COVID')
    NON_COVID_DIR = os.path.join(DATA_DIR, 'non-COVID')

    # 图像参数
    IMG_HEIGHT = 224
    IMG_WIDTH = 224
    IMG_CHANNELS = 3
    BATCH_SIZE = 32

    # 训练参数
    EPOCHS = 50
    LEARNING_RATE = 1e-4
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.15

    # 模型保存路径
    MODEL_DIR = 'models_pytorch'
    RESULTS_DIR = 'results_pytorch'
    LOG_DIR = 'logs_pytorch'

    # 创建必要的目录
    for dir_path in [MODEL_DIR, RESULTS_DIR, LOG_DIR]:
        os.makedirs(dir_path, exist_ok=True)


config = Config()

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n使用设备: {device}")


# ============ 1. 自定义数据集 ============
class COVIDDataset(Dataset):
    """自定义数据集类"""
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

        # 加载图片
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        label_idx = self.class_to_idx[label]
        return image, label_idx


# ============ 2. 数据加载类 ============
class DataLoaderManager:
    def __init__(self, config):
        self.config = config

    def load_and_preprocess_data(self):
        """加载和预处理数据"""
        covid_images = list(Path(self.config.COVID_DIR).glob('*.png')) + \
                       list(Path(self.config.COVID_DIR).glob('*.jpg')) + \
                       list(Path(self.config.COVID_DIR).glob('*.jpeg'))
        non_covid_images = list(Path(self.config.NON_COVID_DIR).glob('*.png')) + \
                           list(Path(self.config.NON_COVID_DIR).glob('*.jpg')) + \
                           list(Path(self.config.NON_COVID_DIR).glob('*.jpeg'))

        print(f"\nCOVID图片数量: {len(covid_images)}")
        print(f"Non-COVID图片数量: {len(non_covid_images)}")

        df_covid = pd.DataFrame({
            'path': [str(p) for p in covid_images],
            'label': 'COVID'
        })

        df_non_covid = pd.DataFrame({
            'path': [str(p) for p in non_covid_images],
            'label': 'non-COVID'
        })

        df_all = pd.concat([df_covid, df_non_covid], ignore_index=True)
        df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)
        df_all['label_num'] = (df_all['label'] == 'COVID').astype(int)

        train_val_df, test_df = train_test_split(
            df_all, test_size=self.config.TEST_SPLIT,
            random_state=42, stratify=df_all['label_num']
        )

        train_df, val_df = train_test_split(
            train_val_df, test_size=self.config.VALIDATION_SPLIT,
            random_state=42, stratify=train_val_df['label_num']
        )

        print(f"\n训练集: {len(train_df)}")
        print(f"验证集: {len(val_df)}")
        print(f"测试集: {len(test_df)}")

        return train_df, val_df, test_df

    def create_data_loaders(self, train_df, val_df, test_df):
        """创建数据加载器"""
        # 数据增强
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.RandomAffine(0, shear=0.2, translate=(0.2, 0.2)),
            transforms.ColorJitter(brightness=0.2),
            transforms.Resize((self.config.IMG_HEIGHT, self.config.IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        val_test_transform = transforms.Compose([
            transforms.Resize((self.config.IMG_HEIGHT, self.config.IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        # 创建数据集
        train_dataset = COVIDDataset(train_df, transform=train_transform)
        val_dataset = COVIDDataset(val_df, transform=val_test_transform)
        test_dataset = COVIDDataset(test_df, transform=val_test_transform)

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
            num_workers=0,  # Windows下建议设为0
            pin_memory=True if torch.cuda.is_available() else False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )

        return train_loader, val_loader, test_loader


# ============ 3. 模型构建 ============
class COVIDClassifier:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.optimizer = None
        self.criterion = nn.BCEWithLogitsLoss()
        self.history = {'train_loss': [], 'train_acc': [],
                        'val_loss': [], 'val_acc': []}

    def build_model(self, base_model_name='resnet50'):
        """构建模型"""
        if base_model_name == 'resnet50':
            base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            in_features = base_model.fc.in_features
            base_model.fc = nn.Identity()  # 移除原始全连接层
        elif base_model_name == 'densenet121':
            base_model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
            in_features = base_model.classifier.in_features
            base_model.classifier = nn.Identity()
        elif base_model_name == 'efficientnet':
            base_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            in_features = base_model.classifier[1].in_features
            base_model.classifier = nn.Identity()
        else:
            raise ValueError(f"不支持的模型: {base_model_name}")

        # 冻结基础模型
        for param in base_model.parameters():
            param.requires_grad = False

        # 自定义分类头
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
            nn.Linear(256, 1)  # 二分类输出
        )

        # 组合模型
        class CustomModel(nn.Module):
            def __init__(self, backbone, classifier):
                super(CustomModel, self).__init__()
                self.backbone = backbone
                self.classifier = classifier

            def forward(self, x):
                features = self.backbone(x)
                return self.classifier(features)

        self.model = CustomModel(base_model, classifier)
        self.model = self.model.to(device)

        # 优化器
        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.config.LEARNING_RATE
        )

        return self.model

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            preds = torch.sigmoid(outputs) > 0.5
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # 每100个batch打印一次
            if (batch_idx + 1) % 100 == 0:
                print(f"  Batch [{batch_idx+1}/{len(train_loader)}], "
                      f"Loss: {loss.item():.4f}, Acc: {correct/total*100:.2f}%")

        return total_loss / len(train_loader), correct / total

    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                preds = torch.sigmoid(outputs) > 0.5
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        return total_loss / len(val_loader), correct / total

    def train(self, train_loader, val_loader):
        """训练模型"""
        if self.model is None:
            raise ValueError("请先构建模型")

        print("\n" + "=" * 50)
        print("开始训练...")
        print("=" * 50)

        best_val_acc = 0
        patience_counter = 0

        for epoch in range(self.config.EPOCHS):
            epoch_start = time.time()

            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)

            # 验证
            val_loss, val_acc = self.validate(val_loader)

            # 保存历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # 打印epoch结果
            epoch_time = time.time() - epoch_start
            print(f"Epoch [{epoch+1}/{self.config.EPOCHS}] 完成, "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%, "
                  f"用时: {epoch_time:.2f}s")

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                }, os.path.join(self.config.MODEL_DIR, 'best_model.pth'))
                print(f"  ✅ 保存最佳模型 (验证准确率: {val_acc*100:.2f}%)")
                patience_counter = 0
            else:
                patience_counter += 1

            # 早停
            if patience_counter >= 10:
                print(f"  ⏹️ 早停触发，停止训练")
                break

        return self.history

    def fine_tune(self, train_loader, val_loader, num_layers=20):
        """微调模型"""
        print("\n" + "=" * 50)
        print("开始微调...")
        print("=" * 50)

        # 解冻最后num_layers层
        backbone = self.model.backbone
        layers = list(backbone.children())
        for layer in layers[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

        # 重新设置优化器（降低学习率）
        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.config.LEARNING_RATE / 10
        )

        # 训练20个epoch
        fine_tune_history = {'train_loss': [], 'train_acc': [],
                            'val_loss': [], 'val_acc': []}

        best_val_acc = 0
        patience_counter = 0

        for epoch in range(20):
            epoch_start = time.time()

            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)

            fine_tune_history['train_loss'].append(train_loss)
            fine_tune_history['train_acc'].append(train_acc)
            fine_tune_history['val_loss'].append(val_loss)
            fine_tune_history['val_acc'].append(val_acc)

            epoch_time = time.time() - epoch_start
            print(f"Fine-tune Epoch [{epoch+1}/20] 完成, "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%, "
                  f"用时: {epoch_time:.2f}s")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                }, os.path.join(self.config.MODEL_DIR, 'best_model_finetuned.pth'))
                print(f"  ✅ 保存最佳微调模型 (验证准确率: {val_acc*100:.2f}%)")
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= 10:
                print(f"  ⏹️ 早停触发，停止微调")
                break

        return fine_tune_history


# ============ 4. 模型评估 ============
class ModelEvaluator:
    def __init__(self, config, model):
        self.config = config
        self.model = model

    def evaluate(self, test_loader):
        """评估模型性能"""
        self.model.eval()

        all_preds = []
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                outputs = self.model(inputs)
                probs = torch.sigmoid(outputs).cpu().numpy().flatten()
                preds = (probs > 0.5).astype(int)

                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(labels.numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_pred_prob = np.array(all_probs)

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)

        print("\n" + "=" * 50)
        print("📊 模型评估结果")
        print("=" * 50)
        print(f"准确率 (Accuracy):  {accuracy:.4f} ({accuracy * 100:.2f}%)")
        print(f"精确率 (Precision): {precision:.4f} ({precision * 100:.2f}%)")
        print(f"召回率 (Recall):    {recall:.4f} ({recall * 100:.2f}%)")
        print(f"F1分数 (F1-Score):  {f1:.4f} ({f1 * 100:.2f}%)")

        print("\n分类报告:")
        print(classification_report(y_true, y_pred, target_names=['non-COVID', 'COVID']))

        return y_true, y_pred, y_pred_prob

    def plot_confusion_matrix(self, y_true, y_pred):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['non-COVID', 'COVID'],
                    yticklabels=['non-COVID', 'COVID'])
        plt.title('混淆矩阵', fontsize=14)
        plt.xlabel('预测标签', fontsize=12)
        plt.ylabel('真实标签', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.RESULTS_DIR, 'confusion_matrix.png'), dpi=150)
        plt.show()

    def plot_roc_curve(self, y_true, y_pred_prob):
        """绘制ROC曲线"""
        fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC曲线 (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率', fontsize=12)
        plt.ylabel('真阳性率', fontsize=12)
        plt.title('ROC曲线', fontsize=14)
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.RESULTS_DIR, 'roc_curve.png'), dpi=150)
        plt.show()

    def plot_training_history(self, history, title_prefix=""):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # 损失
        axes[0].plot(history['train_loss'], label='训练损失', linewidth=2)
        axes[0].plot(history['val_loss'], label='验证损失', linewidth=2)
        axes[0].set_title(f'{title_prefix}模型损失', fontsize=14)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 准确率
        axes[1].plot(history['train_acc'], label='训练准确率', linewidth=2)
        axes[1].plot(history['val_acc'], label='验证准确率', linewidth=2)
        axes[1].set_title(f'{title_prefix}模型准确率', fontsize=14)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.config.RESULTS_DIR, f'{title_prefix}training_history.png'), dpi=150)
        plt.show()


# ============ 5. 主函数 ============
def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("🏥 胸部CT COVID-19 识别系统 (PyTorch)")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/6] 加载数据...")
    data_manager = DataLoaderManager(config)
    train_df, val_df, test_df = data_manager.load_and_preprocess_data()

    # 2. 创建数据加载器
    print("\n[2/6] 创建数据加载器...")
    train_loader, val_loader, test_loader = data_manager.create_data_loaders(
        train_df, val_df, test_df
    )

    # 3. 构建模型
    print("\n[3/6] 构建模型...")
    classifier = COVIDClassifier(config)
    model = classifier.build_model(base_model_name='resnet50')

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 4. 训练模型
    print("\n[4/6] 开始训练模型...")
    history = classifier.train(train_loader, val_loader)

    # 5. 微调模型
    print("\n[5/6] 微调模型...")
    fine_tune_history = classifier.fine_tune(train_loader, val_loader, num_layers=20)

    # 6. 评估模型
    print("\n[6/6] 评估模型...")
    evaluator = ModelEvaluator(config, model)
    y_true, y_pred, y_pred_prob = evaluator.evaluate(test_loader)

    # 绘制评估图表
    print("\n生成评估图表...")
    evaluator.plot_confusion_matrix(y_true, y_pred)
    evaluator.plot_roc_curve(y_true, y_pred_prob)
    evaluator.plot_training_history(history, title_prefix="初始")
    evaluator.plot_training_history(fine_tune_history, title_prefix="微调后")

    # 保存最终模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config.__dict__,
    }, os.path.join(config.MODEL_DIR, 'final_model.pth'))

    print(f"\n✅ 模型已保存到: {os.path.join(config.MODEL_DIR, 'final_model.pth')}")
    print(f"✅ 评估图表已保存到: {config.RESULTS_DIR}/")
    print("\n🎉 训练完成！")

    return model, classifier, evaluator


# 运行主函数
if __name__ == "__main__":
    model, classifier, evaluator = main()