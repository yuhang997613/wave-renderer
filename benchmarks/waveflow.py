
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
"""
WaveFlow - 类 TensorFlow 的专注波与神经认知强化工具

提供高级 API 用于构建、训练和部署神经认知模型：
- Wave API: 类 TensorFlow/Keras 的高级接口
- 专注波模块：注意力波、频率波、时间波
- 神经认知增强：跨模态、主观联系、交互式理解
- 可视化工具：波形图、注意力图、神经标记
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Union, Any, Callable
from dataclasses import dataclass, field
import numpy as np
from datetime import datetime
import json
import os

# 项目路径
project_root = os.path.abspath(str(_Path(__file__).resolve().parents[1]))
import sys
sys.path.insert(0, project_root)

from neurocognitive.language_architecture import NeurocognitiveLanguageArchitecture, NeurocognitiveConfig
from neurocognitive.multisensory_integration import DynamicCrossModalAttention, CrossModalConfig
from neurocognitive.subjective_linking import EmotionCognitionIntegrator, SubjectiveConfig
from neurocognitive.interactive_understanding import TheoryOfMindModule, InteractiveConfig
from neurocognitive.liquid_neural_network import LTCCell


# ==================== 数据类 ====================

@dataclass
class WaveConfig:
    """专注波配置"""
    # 波参数
    wave_frequency: float = 10.0  # Hz
    wave_amplitude: float = 1.0
    wave_phase: float = 0.0
    
    # 注意力参数
    attention_heads: int = 8
    attention_dropout: float = 0.1
    attention_wave_modulation: bool = True
    
    # 神经认知参数
    cross_modal_enabled: bool = True
    emotion_enabled: bool = True
    tom_enabled: bool = True
    
    # 训练参数
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    clip_norm: float = 1.0


@dataclass
class TrainingResult:
    """训练结果"""
    epoch: int
    train_loss: float
    val_loss: float
    metrics: Dict[str, float] = field(default_factory=dict)
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


@dataclass
class WaveOutput:
    """专注波输出"""
    wave_state: torch.Tensor
    attention_weights: torch.Tensor
    neural_markers: Dict[str, torch.Tensor]
    hidden_states: List[torch.Tensor] = field(default_factory=list)
    
    def __getitem__(self, key):
        if key == 'wave_state':
            return self.wave_state
        elif key == 'attention_weights':
            return self.attention_weights
        elif key == 'neural_markers':
            return self.neural_markers
        raise KeyError(key)


# ==================== 专注波模块 ====================

class AttentionWave(nn.Module):
    """
    注意力波模块
    
    使用正弦/余弦波调制注意力权重
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        frequency: float = 10.0,
        amplitude: float = 1.0
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.frequency = frequency
        self.amplitude = amplitude
        
        # QKV 投影
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # 波参数（可学习）
        self.wave_frequency = nn.Parameter(torch.tensor(frequency))
        self.wave_amplitude = nn.Parameter(torch.tensor(amplitude))
        
        # 温度参数
        self.temperature = nn.Parameter(torch.tensor(1.0))
    
    def _wave_modulation(
        self,
        attention_scores: torch.Tensor,
        seq_len: int
    ) -> torch.Tensor:
        """
        波形调制注意力
        
        Args:
            attention_scores: 注意力分数 [batch, heads, seq, seq]
            seq_len: 序列长度
        
        Returns:
            调制后的注意力
        """
        # 创建时间轴
        t = torch.arange(seq_len, device=attention_scores.device).float()
        
        # 正弦波调制
        wave = torch.sin(2 * np.pi * self.wave_frequency * t / 100.0)
        wave = wave * self.wave_amplitude
        
        # 应用到注意力分数
        modulation = 1.0 + wave.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        modulated = attention_scores * modulation
        
        return modulated
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入 [batch, seq_len, embed_dim]
            mask: 注意力掩码
        
        Returns:
            (output, attention_weights)
        """
        batch_size, seq_len, _ = x.size()
        
        # QKV 投影
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5 * self.temperature)
        
        # 波形调制
        if self.training:
            scores = self._wave_modulation(scores, seq_len)
        
        # 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 注意力权重
        attn_weights = F.softmax(scores, dim=-1)
        
        # 应用注意力
        attn_output = torch.matmul(attn_weights, v)
        
        # 合并头
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        
        # 输出投影
        output = self.out_proj(attn_output)
        
        return output, attn_weights


class FrequencyWave(nn.Module):
    """
    频率波模块
    
    多频率成分的波形编码
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_frequencies: int = 10,
        frequency_range: Tuple[float, float] = (1.0, 100.0)
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_frequencies = num_frequencies
        
        # 频率成分（可学习）
        self.frequencies = nn.Parameter(
            torch.linspace(frequency_range[0], frequency_range[1], num_frequencies)
        )
        
        # 振幅（可学习）
        self.amplitudes = nn.Parameter(torch.ones(num_frequencies))
        
        # 相位（可学习）
        self.phases = nn.Parameter(torch.zeros(num_frequencies))
        
        # 投影层
        self.projection = nn.Linear(num_frequencies, embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        频率波编码
        
        Args:
            x: 输入 [batch, seq_len, embed_dim]
        
        Returns:
            频率编码输出
        """
        batch_size, seq_len, _ = x.size()
        
        # 时间轴
        t = torch.arange(seq_len, device=x.device).float().unsqueeze(0).unsqueeze(-1)
        
        # 多频率叠加
        waves = []
        for i in range(self.num_frequencies):
            wave = self.amplitudes[i] * torch.sin(
                2 * np.pi * self.frequencies[i] * t / 100.0 + self.phases[i]
            )
            waves.append(wave)
        
        # 叠加所有频率成分
        combined = torch.cat(waves, dim=-1)
        
        # 投影到嵌入维度
        encoded = self.projection(combined)
        
        # 与输入相加
        output = x + encoded
        
        return output


class NeurocognitiveWave(nn.Module):
    """
    神经认知波模块
    
    整合神经认知功能的波形处理
    """
    
    def __init__(
        self,
        config: WaveConfig,
        input_dim: int = 128,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        self.config = config
        
        # 注意力波
        self.attention_wave = AttentionWave(
            embed_dim=hidden_dim,
            num_heads=config.attention_heads,
            frequency=config.wave_frequency,
            amplitude=config.wave_amplitude
        )
        
        # 频率波
        self.frequency_wave = FrequencyWave(
            embed_dim=hidden_dim,
            num_frequencies=10
        )
        
        # 输入投影
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # 液态神经网络单元（可选）
        if config.tom_enabled:
            self.ltc_cell = LTCCell(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_neurons=16
            )
        else:
            self.ltc_cell = None
    
    def forward(
        self,
        x: torch.Tensor,
        cross_modal_input: Optional[torch.Tensor] = None,
        emotion_input: Optional[torch.Tensor] = None
    ) -> WaveOutput:
        """
        神经认知波前向传播
        
        Args:
            x: 输入序列
            cross_modal_input: 跨模态输入（可选）
            emotion_input: 情绪输入（可选）
        
        Returns:
            WaveOutput
        """
        batch_size, seq_len, _ = x.size()
        
        # 输入投影
        x = self.input_projection(x)
        
        # 注意力波
        attn_output, attn_weights = self.attention_wave(self.norm1(x))
        x = x + attn_output
        
        # 频率波
        x = self.frequency_wave(x)
        
        # 前馈网络
        ff_output = self.feed_forward(self.norm2(x))
        x = x + ff_output
        
        # 液态神经网络（可选）
        hidden_states = [x]
        if self.ltc_cell is not None and seq_len > 1:
            # 简化的 LTC 处理
            ltc_output = x  # 实际应用 LTCCell
            hidden_states.append(ltc_output)
        
        # 神经标记（模拟 N400/P600）
        neural_markers = {
            'n400': x.mean(dim=1),  # 简化的 N400
            'p600': x.max(dim=1)[0]  # 简化的 P600
        }
        
        return WaveOutput(
            wave_state=x,
            attention_weights=attn_weights,
            neural_markers=neural_markers,
            hidden_states=hidden_states
        )


# ==================== WaveFlow 高级 API ====================

class WaveFlowModel(nn.Module):
    """
    WaveFlow 模型 - 类 Keras 的高级 API
    
    使用方式:
        model = WaveFlowModel(config)
        model.compile(optimizer='adam', loss='mse')
        history = model.fit(train_data, epochs=10)
        results = model.evaluate(test_data)
    """
    
    def __init__(self, config: Optional[WaveConfig] = None):
        super().__init__()
        
        self.config = config or WaveConfig()
        
        # 核心神经认知波模块
        self.wave_module = NeurocognitiveWave(
            config=self.config,
            input_dim=128,
            hidden_dim=256
        )
        
        # 跨模态注意力（可选）
        if self.config.cross_modal_enabled:
            cm_config = CrossModalConfig()
            self.cross_modal_attention = DynamicCrossModalAttention(cm_config)
        else:
            self.cross_modal_attention = None
        
        # 情绪编码（可选）
        if self.config.emotion_enabled:
            emotion_config = SubjectiveConfig()
            self.emotion_encoder = EmotionCognitionIntegrator(emotion_config)
        else:
            self.emotion_encoder = None
        
        # 输出层
        self.output_layer = nn.Linear(256, 1)
        
        # 训练历史
        self.history = {
            'loss': [],
            'metrics': []
        }
    
    def compile(
        self,
        optimizer: str = 'adam',
        loss: str = 'mse',
        metrics: Optional[List[str]] = None,
        learning_rate: float = 0.001
    ):
        """
        编译模型
        
        Args:
            optimizer: 优化器名称
            loss: 损失函数
            metrics: 评估指标
            learning_rate: 学习率
        """
        # 创建优化器
        if optimizer == 'adam':
            self.optimizer = torch.optim.Adam(
                self.parameters(),
                lr=learning_rate,
                weight_decay=self.config.weight_decay
            )
        elif optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(
                self.parameters(),
                lr=learning_rate,
                momentum=0.9,
                weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"不支持的优化器：{optimizer}")
        
        # 损失函数
        if loss == 'mse':
            self.loss_fn = nn.MSELoss()
        elif loss == 'cross_entropy':
            self.loss_fn = nn.CrossEntropyLoss()
        elif loss == 'bce':
            self.loss_fn = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"不支持的损失函数：{loss}")
        
        # 指标
        self.metrics = metrics or ['loss']
        
        print(f"✓ 模型已编译")
        print(f"  优化器：{optimizer}")
        print(f"  损失函数：{loss}")
        print(f"  学习率：{learning_rate}")
    
    def forward(
        self,
        x: torch.Tensor,
        **kwargs
    ) -> WaveOutput:
        """前向传播"""
        return self.wave_module(x, **kwargs)
    
    def train_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Dict[str, float]:
        """
        单个训练步骤
        
        Args:
            batch: (inputs, targets)
        
        Returns:
            指标字典
        """
        self.train()
        
        inputs, targets = batch
        
        # 前向传播
        self.optimizer.zero_grad()
        outputs = self(inputs)
        
        # 计算损失
        predictions = self.output_layer(outputs.wave_state)
        loss = self.loss_fn(predictions, targets)
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if self.config.clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.parameters(),
                self.config.clip_norm
            )
        
        self.optimizer.step()
        
        # 计算指标
        metrics = {'loss': loss.item()}
        
        return metrics
    
    def eval_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Dict[str, float]:
        """评估步骤"""
        self.eval()
        
        inputs, targets = batch
        
        with torch.no_grad():
            outputs = self(inputs)
            predictions = self.output_layer(outputs.wave_state)
            loss = self.loss_fn(predictions, targets)
        
        return {'loss': loss.item()}
    
    def fit(
        self,
        train_data: torch.utils.data.DataLoader,
        val_data: Optional[torch.utils.data.DataLoader] = None,
        epochs: int = 10,
        verbose: int = 1
    ) -> Dict[str, List[float]]:
        """
        训练模型
        
        Args:
            train_data: 训练数据加载器
            val_data: 验证数据加载器
            epochs: 训练轮数
            verbose: 详细程度
        
        Returns:
            训练历史
        """
        print(f"\n开始训练，共 {epochs} 轮")
        print(f"训练批次：{len(train_data)}")
        
        history = {'loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            # 训练
            train_losses = []
            for batch_idx, batch in enumerate(train_data):
                metrics = self.train_step(batch)
                train_losses.append(metrics['loss'])
                
                if verbose > 1 and batch_idx % 10 == 0:
                    print(f"  Epoch {epoch+1}/{epochs}, Batch {batch_idx}: "
                          f"Loss = {metrics['loss']:.4f}")
            
            avg_train_loss = np.mean(train_losses)
            history['loss'].append(avg_train_loss)
            
            # 验证
            if val_data is not None:
                val_losses = []
                for batch in val_data:
                    metrics = self.eval_step(batch)
                    val_losses.append(metrics['loss'])
                
                avg_val_loss = np.mean(val_losses)
                history['val_loss'].append(avg_val_loss)
            
            # 打印进度
            if verbose > 0:
                msg = f"Epoch {epoch+1}/{epochs} - "
                msg += f"Loss: {avg_train_loss:.4f}"
                if val_data is not None:
                    msg += f" - Val Loss: {avg_val_loss:.4f}"
                print(msg)
        
        self.history = history
        return history
    
    def evaluate(
        self,
        test_data: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            test_data: 测试数据加载器
        
        Returns:
            指标字典
        """
        self.eval()
        
        all_metrics = {'loss': []}
        
        with torch.no_grad():
            for batch in test_data:
                metrics = self.eval_step(batch)
                for key, value in metrics.items():
                    if key not in all_metrics:
                        all_metrics[key] = []
                    all_metrics[key].append(value)
        
        # 平均指标
        results = {
            key: np.mean(values)
            for key, values in all_metrics.items()
        }
        
        print("\n评估结果:")
        for key, value in results.items():
            print(f"  {key}: {value:.4f}")
        
        return results
    
    def predict(
        self,
        data: torch.Tensor
    ) -> torch.Tensor:
        """
        预测
        
        Args:
            data: 输入数据
        
        Returns:
            预测结果
        """
        self.eval()
        
        with torch.no_grad():
            outputs = self(data)
            predictions = self.output_layer(outputs.wave_state)
        
        return predictions
    
    def save(
        self,
        path: str,
        include_optimizer: bool = True
    ):
        """保存模型"""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'history': self.history,
            'timestamp': datetime.now().isoformat()
        }
        
        if include_optimizer and hasattr(self, 'optimizer'):
            checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()
        
        torch.save(checkpoint, path)
        print(f"✓ 模型已保存到：{path}")
    
    def load(
        self,
        path: str,
        load_optimizer: bool = True
    ):
        """加载模型"""
        checkpoint = torch.load(path, map_location='cpu')
        
        self.load_state_dict(checkpoint['model_state_dict'])
        self.config = checkpoint['config']
        self.history = checkpoint['history']
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"✓ 模型已从 {path} 加载")


# ==================== 可视化工具 ====================

class WaveVisualizer:
    """专注波可视化工具"""
    
    @staticmethod
    def plot_attention_weights(
        attention_weights: torch.Tensor,
        title: str = "注意力权重"
    ):
        """绘制注意力权重"""
        try:
            import matplotlib.pyplot as plt
            
            # 转换为 numpy
            attn = attention_weights.cpu().numpy()
            
            # 创建图形
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # 热力图
            im = axes[0].imshow(attn[0], cmap='viridis', aspect='auto')
            axes[0].set_title(f"{title} - 热力图")
            axes[0].set_xlabel("Key")
            axes[0].set_ylabel("Query")
            plt.colorbar(im, ax=axes[0])
            
            # 曲线图
            axes[1].plot(attn[0].mean(axis=0))
            axes[1].set_title(f"{title} - 平均值")
            axes[1].set_xlabel("位置")
            axes[1].set_ylabel("注意力")
            
            plt.tight_layout()
            plt.savefig(f"attention_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            print(f"✓ 注意力图已保存")
            
        except ImportError:
            print("⚠ 未安装 matplotlib，无法绘图")
    
    @staticmethod
    def plot_wave_state(
        wave_state: torch.Tensor,
        title: str = "波状态"
    ):
        """绘制波状态"""
        try:
            import matplotlib.pyplot as plt
            
            state = wave_state.cpu().numpy()
            
            fig, axes = plt.subplots(2, 1, figsize=(10, 6))
            
            # 均值时间序列
            axes[0].plot(state.mean(axis=-1)[0])
            axes[0].set_title(f"{title} - 均值时间序列")
            axes[0].set_xlabel("时间步")
            axes[0].set_ylabel("激活")
            
            # 标准差
            axes[1].plot(state.std(axis=-1)[0])
            axes[1].set_title(f"{title} - 标准差")
            axes[1].set_xlabel("时间步")
            axes[1].set_ylabel("变化")
            
            plt.tight_layout()
            plt.savefig(f"wave_state_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            print(f"✓ 波状态图已保存")
            
        except ImportError:
            print("⚠ 未安装 matplotlib")
    
    @staticmethod
    def plot_training_history(
        history: Dict[str, List[float]],
        title: str = "训练历史"
    ):
        """绘制训练历史"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # 损失曲线
            if 'loss' in history:
                axes[0].plot(history['loss'], label='Train Loss')
            if 'val_loss' in history:
                axes[0].plot(history['val_loss'], label='Val Loss')
            axes[0].set_title(f"{title} - 损失")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Loss")
            axes[0].legend()
            axes[0].grid(True)
            
            # 学习率（如果有）
            if 'lr' in history:
                axes[1].plot(history['lr'])
                axes[1].set_title("学习率")
                axes[1].set_xlabel("Epoch")
                axes[1].set_ylabel("LR")
                axes[1].grid(True)
            
            plt.tight_layout()
            plt.savefig(f"training_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            print(f"✓ 训练历史图已保存")
            
        except ImportError:
            print("⚠ 未安装 matplotlib")


# ==================== 使用示例 ====================

def create_sample_data(
    num_samples: int = 100,
    seq_len: int = 10,
    embed_dim: int = 128
) -> torch.utils.data.TensorDataset:
    """创建示例数据"""
    X = torch.randn(num_samples, seq_len, embed_dim)
    y = torch.randn(num_samples, seq_len, 1)
    return torch.utils.data.TensorDataset(X, y)


if __name__ == "__main__":
    print("="*70)
    print("WaveFlow - 专注波与神经认知强化工具")
    print("="*70)
    
    # 1. 创建配置
    print("\n1. 创建配置")
    config = WaveConfig(
        wave_frequency=10.0,
        attention_heads=8,
        cross_modal_enabled=True,
        emotion_enabled=True
    )
    
    # 2. 创建模型
    print("\n2. 创建模型")
    model = WaveFlowModel(config)
    print(f"模型参数量：{sum(p.numel() for p in model.parameters()):,}")
    
    # 3. 编译模型
    print("\n3. 编译模型")
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['loss'],
        learning_rate=0.001
    )
    
    # 4. 创建数据
    print("\n4. 创建示例数据")
    dataset = create_sample_data(num_samples=50, seq_len=10, embed_dim=128)
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=4, shuffle=True
    )
    
    # 5. 训练模型
    print("\n5. 训练模型（3 轮示例）")
    history = model.fit(train_loader, epochs=3, verbose=1)
    
    # 6. 可视化
    print("\n6. 可视化")
    WaveVisualizer.plot_training_history(history)
    
    # 7. 测试前向传播
    print("\n7. 测试前向传播")
    test_input = torch.randn(2, 10, 128)
    outputs = model(test_input)
    print(f"波状态形状：{outputs.wave_state.shape}")
    print(f"注意力权重形状：{outputs.attention_weights.shape}")
    
    # 8. 保存模型
    print("\n8. 保存模型")
    model.save("waveflow_model.pt")
    
    print("\n" + "="*70)
    print("WaveFlow 演示完成！")
    print("="*70)
