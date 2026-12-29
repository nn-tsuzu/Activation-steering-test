"""Activation Steering Engine for Local Small Language Models.

このモジュールは、PyTorchのForward Hookを活用して、
Transformerモデルの中間層（Residual Stream）に
方向ベクトル（Steering Vector）を加算介入する推論エンジンを提供する。
"""
import torch
from tqdm import tqdm
from typing import Any, Dict, List, Optional, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer


class ActivationSteeringEngine:
    """中間層の隠れ状態に方向ベクトルを直接加算する推論エンジン。"""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self.active_steerings: Dict[int, Tuple[torch.Tensor, float]] = {}

    def extract_steering_vectors(
        self,
        positive_texts: List[str],
        negative_texts: List[str],
        layers: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, float]]:
        """
        プロンプトのペアからPCAを用いてベクトルを抽出する

        Args:
            positive_texts: 正の方向を表すテキスト群。
            negative_texts: 負の方向を表すテキスト群。
            layers: 抽出対象のレイヤー番号リスト。Noneの場合は全層。

        Returns:
            (steering_vectors, explained_variance_ratios) のタプル。
        """
        if len(positive_texts) != len(negative_texts):
            raise ValueError(f"{len(positive_texts)} != {len(negative_texts)}: ペア文の件数が一致していません。")

        try:
            num_layers = self.model.config.num_hidden_layers
        except:
            num_layers = self.model.model.language_model.config.num_hidden_layers
        
        print("num_layers: ", num_layers)
        target_layers = layers if layers is not None else list(range(num_layers))

        # 各ペアの各レイヤー差分ベクトルを蓄積する
        diffs_per_layer: Dict[int, List[torch.Tensor]] = {layer_idx: [] for layer_idx in target_layers}

        self.model.eval()
        with torch.no_grad():
            for pos_text, neg_text in tqdm(zip(positive_texts, negative_texts), desc="Getting hidden states: "):
                # ポジティブ文の隠れ状態を取得
                pos_inputs = self.tokenizer(pos_text, return_tensors="pt").to(self.device)
                pos_outputs = self.model(**pos_inputs, output_hidden_states=True)
                # ネガティブ文の隠れ状態を取得
                neg_inputs = self.tokenizer(neg_text, return_tensors="pt").to(self.device)
                neg_outputs = self.model(**neg_inputs, output_hidden_states=True)

                # 各レイヤーの最終トークンの隠れ状態差分を計算
                for layer_idx in target_layers:
                    # hidden_states[0]はEmbedding出力、[1]以降が各レイヤー出力
                    pos_hidden = pos_outputs.hidden_states[layer_idx + 1]
                    neg_hidden = neg_outputs.hidden_states[layer_idx + 1]

                    # 最終トークンのベクトル (hidden_size,)
                    pos_last = pos_hidden[0, -1, :].to(torch.float32)
                    neg_last = neg_hidden[0, -1, :].to(torch.float32)
                    diff = pos_last - neg_last
                    diffs_per_layer[layer_idx].append(diff)

        steering_vectors: Dict[int, torch.Tensor] = {}
        explained_ratios: Dict[int, float] = {}

        # 各レイヤーごとに主成分分析（SVD）を実施して第1主成分を抽出
        for layer_idx in tqdm(target_layers, desc="Getting PCA: "):
            # 差分行列 (N, hidden_dim)
            diff_matrix = torch.stack(diffs_per_layer[layer_idx], dim=0)
            # 中心化（平均差分を減算）
            mean_diff = torch.mean(diff_matrix, dim=0, keepdim=True)
            centered = diff_matrix - mean_diff

            # 特異値分解 (SVD) による主成分分析
            # U: (N, N), S: (min(N, D),), Vh: (min(N, D), D)
            _, s, vh = torch.linalg.svd(centered, full_matrices=False)

            # 第1主成分ベクトル (hidden_dim,)
            first_pc = vh[0]

            # ベクトルの符号を平均差分の向きと揃える（正の内積を確保）
            dot_product = torch.dot(first_pc, mean_diff.squeeze(0))
            if dot_product < 0:
                first_pc = -first_pc

            # 単位ベクトルに正規化
            unit_vector = first_pc / torch.norm(first_pc, p=2)
            steering_vectors[layer_idx] = unit_vector.to(self.device)

            # 第1主成分の寄与率（分散説明率）の計算
            variance_explained = (s[0] ** 2) / torch.sum(s ** 2)
            explained_ratios[layer_idx] = float(variance_explained.item())
        return steering_vectors, explained_ratios

    def apply_steering(self, steering_vectors: Dict[int, torch.Tensor], alpha: float,) -> None:
        """
        指定されたレイヤー群にステアリングベクトルを一括適用する。

        Args:
            steering_vectors: レイヤーごとの単位ベクトル辞書。
            alpha: ステアリング強度係数（正でポジティブ、負でネガティブ）。
        """
        # 既存のフックをクリア
        self.clear_hooks()

        for layer_idx, vector in steering_vectors.items():
            self._register_single_hook(layer_idx, vector, alpha)

    def _register_single_hook(self, layer_idx: int, vector: torch.Tensor, alpha: float,) -> None:
        """単一レイヤーにForward Hookを登録する内部メソッド。"""
        # 重みテンソルと同じデバイス・データ型に合わせる
        target_dtype = self.model.dtype
        scaled_vector = (vector * alpha).to(device=self.device, dtype=target_dtype)

        def steering_hook_fn(module: torch.nn.Module, args: Tuple[Any, ...], output: Any,) -> Any:
            """順伝播出力のResidual Streamにステアリングベクトルを加算する。"""
            if isinstance(output, tuple):
                hidden_states = output[0]
                # hidden_states: (batch_size, seq_len, hidden_dim)
                # ブロードキャスト加算で全トークンまたは新規生成トークンへ介入
                modified_states = hidden_states + scaled_vector.view(1, 1, -1)
                return (modified_states,) + output[1:]
            else:
                return output + scaled_vector.view(1, 1, -1)

        try:
            layer_module = self.model.model.layers[layer_idx]
        except:
            layer_module = self.model.model.language_model.layers[layer_idx]
        
        handle = layer_module.register_forward_hook(steering_hook_fn)
        self.hook_handles.append(handle)
        self.active_steerings[layer_idx] = (vector, alpha)

    def clear_hooks(self) -> None:
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()
        self.active_steerings.clear()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> str:
        """
        フックが有効化された状態でテキストを生成

        Args:
            prompt: 入力プロンプト文字列。
            max_new_tokens: 生成する最大トークン数。
            temperature: サンプリング温度。
            top_p: Top-p確率閾値。
            do_sample: サンプリングを行うかどうか。

        Returns:
            生成された応答文字列。
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        self.model.eval()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                # pad_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = outputs[0, prompt_len:]
        decoded_text: str = str(
            self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        )
        return decoded_text.strip()
