from copy import deepcopy
import math

import torch
import torch.nn as nn
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import (
    EgoTrajectoryTargetBuilder,
)

from src.feature_builders.pluto_feature_builder import PlutoFeatureBuilder

from .layers.fourier_embedding import FourierEmbedding
from .layers.transformer import TransformerEncoderLayer
from .modules.agent_encoder import AgentEncoder
from .modules.agent_predictor import AgentPredictor
from .modules.map_encoder import MapEncoder
from .modules.static_objects_encoder import StaticObjectsEncoder
from .modules.planning_decoder import PlanningDecoder
from .layers.mlp_layer import MLPLayer

# no meaning, required by nuplan
trajectory_sampling = TrajectorySampling(num_poses=8, time_horizon=8, interval_length=1)


class PlanningModel(TorchModuleWrapper):
    def __init__(
        self,
        # 每个对象/agent/地图元素被编码之后都会变成长度为 dim 的向量
        dim=128,

        # 单个 agent 的 当前状态特征的维度 
        state_channel=6,
        polygon_channel=6,
        # 单个 agent 的 历史状态特征的维度 
        history_channel=9,
        # 把history_channel*history_steps 维度的历史信息压缩成一个 dim 维度的向量
        # 再用 state_channel 的 6 维当前状态信息 拼接起来，作为 agent 的最终特征表示
        # 使用多少个历史时间步
        history_steps=21,
        # 预测多少个未来时间步
        future_steps=80,
        # Transformer 编码器层数
        encoder_depth=4,
        decoder_depth=4,
        # 每一层 encoder 分配一个从 0 到 drop_path 的 drop 概率
        # 这个值越大，说明越靠近网络末端的层，drop 掉的概率越大
        # 这个技巧可以提升深层网络的训练效果 【是“整层是否被跳过”的概率】
        drop_path=0.2,
        # 每个 Transformer 多头注意力机制的头数
        num_heads=8,
        # Transformer 解码器中间全连接层的 dropout 比例
        dropout=0.1, 
        # 模型会输出6 条候选轨迹 / 模式
        num_modes=6,
        use_ego_history=False,
        state_attn_encoder=True,
        # 状态特征的 dropout 比例
        # 越大，说明训练时随机丢弃的状态特征越多
        # 可以提升模型的泛化能力
        # 比如 state 是 [B, A, state_channel]，
        # 在 state_channel 这维对某些特征置零。
        state_dropout=0.75,
        use_hidden_proj=False,
        cat_x=False,
        ref_free_traj=False,
        feature_builder: PlutoFeatureBuilder = PlutoFeatureBuilder(),
    ) -> None:
        # 父类: TorchModuleWrapper.__init__(...)
        # 
        super().__init__(
            feature_builders=[feature_builder],
            # 取GT轨迹的前8个点作为监督目标
            target_builders=[EgoTrajectoryTargetBuilder(trajectory_sampling)],
            
            future_trajectory_sampling=trajectory_sampling,
        )

        self.dim = dim
        self.history_steps = history_steps
        self.future_steps = future_steps
        self.use_hidden_proj = use_hidden_proj
        self.num_modes = num_modes
        self.radius = feature_builder.radius
        self.ref_free_traj = ref_free_traj
        # 位置编码器(输入3维: x,y,heading, 输出dim维, 高频率64)
        self.pos_emb = FourierEmbedding(3, dim, 64)
        # agent 编码器，把单个 agent 的历史轨迹和当前状态编码成 dim 维向量
   
        self.agent_encoder = AgentEncoder(
            state_channel=state_channel,
            history_channel=history_channel,
            dim=dim,
            hist_steps=history_steps,
            drop_path=drop_path,
            use_ego_history=use_ego_history,
            state_attn_encoder=state_attn_encoder,
            state_dropout=state_dropout,
        )

        self.map_encoder = MapEncoder(
            dim=dim,
            polygon_channel=polygon_channel,
            use_lane_boundary=True,
        )
   
        self.static_objects_encoder = StaticObjectsEncoder(dim=dim)
        # 场景级 Transformer 编码器，让“车 + 道路 + 障碍物”互相看见
        # 然后融合成一个场景特征表示
        self.encoder_blocks = nn.ModuleList(
            TransformerEncoderLayer(dim=dim, num_heads=num_heads, drop_path=dp)
            for dp in [x.item() for x in torch.linspace(0, drop_path, encoder_depth)]
        )
        
        # LayerNorm 归一化层
        self.norm = nn.LayerNorm(dim)
        # 给“其他车（非 ego）”做未来轨迹预测
        self.agent_predictor = AgentPredictor(dim=dim, future_steps=future_steps)
        # trajectory, probability = planning_decoder(...)
        self.planning_decoder = PlanningDecoder(
            num_mode=num_modes,
            decoder_depth=decoder_depth,
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=4,
            dropout=dropout,
            cat_x=cat_x,
            future_steps=future_steps,
        )

        if use_hidden_proj:
            self.hidden_proj = nn.Sequential(
                nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)
            )

        if self.ref_free_traj:
            self.ref_free_decoder = MLPLayer(dim, 2 * dim, future_steps * 4)
        # 全局的“权重初始化策略”
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, data):
        # data 包含了场景中所有对象的信息
        # data = {
        #   "agent": {...}, 
        #   "map": {...}, 
        #   "static_objects": {...}, 
        #   "reference_line": {...}
        # }
        # B： batch size
        # A： agent 数量
        # T： 历史时间步数    
        # P： 多边形数量
        # M： 预测模式数量
        # R： 参考线数量
        # agent_pos: [B, A, 2] 取最后一个历史时间步的位置
        agent_pos = data["agent"]["position"][:, :, self.history_steps - 1]
        # agent_heading: [B, A] 取最后一个历史时间步的朝向
        agent_heading = data["agent"]["heading"][:, :, self.history_steps - 1]
        # agent_mask: [B, A] 取前 history_steps 步
        agent_mask = data["agent"]["valid_mask"][:, :, : self.history_steps]
        
        # polygon_center: [B, P, 3]
        polygon_center = data["map"]["polygon_center"]
        # polygon_mask: [B, P]
        polygon_mask = data["map"]["valid_mask"]

        bs, A = agent_pos.shape[0:2]

        position = torch.cat([agent_pos, polygon_center[..., :2]], dim=1)
        angle = torch.cat([agent_heading, polygon_center[..., 2]], dim=1)
        angle = (angle + math.pi) % (2 * math.pi) - math.pi
        pos = torch.cat([position, angle.unsqueeze(-1)], dim=-1)
        # agent_key_padding：这个掩码表示哪些 agent 是无效的
        # agent_key_padding = true: 这个 agent 完全没出现过，全是 padding → 在 Transformer 里要 mask 掉
        # polygon_key_padding：这个掩码表示哪些多边形是无效的
        # key_padding_mask：把它们拼接在一起，表示场景中哪些对象是无效的    
        agent_key_padding = ~(agent_mask.any(-1))
        polygon_key_padding = ~(polygon_mask.any(-1))
        key_padding_mask = torch.cat([agent_key_padding, polygon_key_padding], dim=-1)
        # 这里会调用agent_encoder.forward(data)！
        # 输出是 x_agent: [B, A, dim]
        x_agent = self.agent_encoder(data)
        # 这里会调用map_encoder.forward(data)！
        # 输出是 x_polygon: [B, P, dim]
        x_polygon = self.map_encoder(data)
        # 这里会调用static_objects_encoder.forward(data)！
        # 输出是  x_static: [B, S, dim]
        # static_pos: [B, S, 3]
        # static_key_padding: [B, S]
        x_static, static_pos, static_key_padding = self.static_objects_encoder(data)
        # 把场景中所有对象的特征拼接在一起
        x = torch.cat([x_agent, x_polygon, x_static], dim=1)

        pos = torch.cat([pos, static_pos], dim=1)
        pos_embed = self.pos_emb(pos)

        key_padding_mask = torch.cat([key_padding_mask, static_key_padding], dim=-1)
        # x: [B, A+P+S, dim]
        # pos_embed: [B, A+P+S, dim]
        # key_padding_mask: [B, A+P+S]
        # 给每个token加上位置编码
        x = x + pos_embed

        for blk in self.encoder_blocks:
            x = blk(x, key_padding_mask=key_padding_mask, return_attn_weights=False)
        x = self.norm(x)
        # 取出“其他车（非 ego）”的特征
        prediction = self.agent_predictor(x[:, 1:A])
        # x[:, 0] 是 ego 的特征
        # 
        ref_line_available = data["reference_line"]["position"].shape[1] > 0

        if ref_line_available:
            # 这里会调用 planning_decoder.forward(...)！
            # outputs  trajectory: [B, R, M, T, 2], probability: [B, R, M]
            trajectory, probability = self.planning_decoder(
                data, {"enc_emb": x, "enc_key_padding_mask": key_padding_mask}
            )
        else:
            trajectory, probability = None, None

        out = {
            "trajectory": trajectory,
            "probability": probability,  # (bs, R, M)
            "prediction": prediction,  # (bs, A-1, T, 2)
        }

        if self.use_hidden_proj:
            out["hidden"] = self.hidden_proj(x[:, 0])

        if self.ref_free_traj:
            ref_free_traj = self.ref_free_decoder(x[:, 0]).reshape(
                bs, self.future_steps, 4
            )
            out["ref_free_trajectory"] = ref_free_traj

        if not self.training:
            if self.ref_free_traj:
                ref_free_traj_angle = torch.arctan2(
                    ref_free_traj[..., 3], ref_free_traj[..., 2]
                )
                ref_free_traj = torch.cat(
                    [ref_free_traj[..., :2], ref_free_traj_angle.unsqueeze(-1)], dim=-1
                )
                out["output_ref_free_trajectory"] = ref_free_traj

            output_prediction = torch.cat(
                [
                    prediction[..., :2] + agent_pos[:, 1:A, None],
                    torch.atan2(prediction[..., 3], prediction[..., 2]).unsqueeze(-1)
                    + agent_heading[:, 1:A, None, None],
                    prediction[..., 4:6],
                ],
                dim=-1,
            )
            out["output_prediction"] = output_prediction

            if trajectory is not None:
                r_padding_mask = ~data["reference_line"]["valid_mask"].any(-1)
                probability.masked_fill_(r_padding_mask.unsqueeze(-1), -1e6)

                angle = torch.atan2(trajectory[..., 3], trajectory[..., 2])
                out_trajectory = torch.cat(
                    [trajectory[..., :2], angle.unsqueeze(-1)], dim=-1
                )

                bs, R, M, T, _ = out_trajectory.shape
                flattened_probability = probability.reshape(bs, R * M)
                best_trajectory = out_trajectory.reshape(bs, R * M, T, -1)[
                    torch.arange(bs), flattened_probability.argmax(-1)
                ]

                out["output_trajectory"] = best_trajectory
                out["candidate_trajectories"] = out_trajectory
            else:
                out["output_trajectory"] = out["output_ref_free_trajectory"]
                out["probability"] = torch.zeros(1, 0, 0)
                out["candidate_trajectories"] = torch.zeros(
                    1, 0, 0, self.future_steps, 3
                )

        return out
