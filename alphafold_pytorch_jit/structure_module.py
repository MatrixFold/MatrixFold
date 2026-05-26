
import math
from torch import nn
import torch
from fastfold.utils.rigid_utils import Rigid, Rotation
from fastfold.common.residue_constants import (
    restype_rigid_group_default_frame,
    restype_atom14_to_rigid_group,
    restype_atom14_mask,
    restype_atom14_rigid_group_positions,
)
from fastfold.model.nn.primitives import ipa_point_weights_init_
from fastfold.utils.geometry.quat_rigid import QuatRigid
from fastfold.utils.geometry.rigid_matrix_vector import Rigid3Array
from fastfold.utils.geometry.vector import Vec3Array
from fastfold.utils.feats import (
    frames_and_literature_positions_to_atom14_pos,
    torsion_angles_to_frames,
)
from fastfold.model.nn.primitives import (
    he_normal_init_,
    final_init_,
)

from fastfold.utils.tensor_utils import (
    dict_multimap,
    permute_final_dims,
    flatten_final_dims,
)
from fastfold.utils.feats import (
    atom14_to_atom37,
)
from typing import Tuple, Dict, Any, Union
from alphafold_pytorch_jit.check import check_tensor
class AngleResnet(nn.Module):
    """
    Implements Algorithm 20, lines 11-14
    """

    def __init__(
        self, c_in: int, c_hidden: int, no_blocks: int, no_angles: int, epsilon: float
    ):        
        """
        Args:
            c_in:
                Input channel dimension
            c_hidden:
                Hidden channel dimension
            no_blocks:
                Number of resnet blocks
            no_angles:
                Number of torsion angles to generate
            epsilon:
                Small constant for normalization
        """
        super(AngleResnet, self).__init__()

        self.c_in = c_in
        self.c_hidden = c_hidden
        self.no_blocks = no_blocks
        self.no_angles = no_angles
        self.eps = epsilon

        self.input_projection_1 = nn.Linear(self.c_in, self.c_hidden)
        self.input_projection = nn.Linear(self.c_in, self.c_hidden)

        self.resblock1 = nn.Linear(self.c_hidden, self.c_hidden)
        self.resblock1_1 = nn.Linear(self.c_hidden, self.c_hidden)
        self.resblock2 = nn.Linear(self.c_hidden, self.c_hidden)
        self.resblock2_1 = nn.Linear(self.c_hidden, self.c_hidden)
        self.resblocks = [(self.resblock1, self.resblock1_1), (self.resblock2, self.resblock2_1)]



        # for _ in range(self.no_blocks):
            # layer = AngleResnetBlock(c_hidden=self.c_hidden)
            # self.layers.append(layer)


        self.unnormalized_angles = nn.Linear(self.c_hidden, self.no_angles)

        self.relu = nn.ReLU()

    def forward(
        self, s: torch.Tensor, s_initial: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            s:
                [*, C_hidden] single embedding
            s_initial:
                [*, C_hidden] single embedding as of the start of the
                StructureModule
        Returns:
            [*, no_angles, 2] predicted angles
        """
        # NOTE: The ReLU's applied to the inputs are absent from the supplement
        # pseudocode but present in the source. For maximal compatibility with
        # the pretrained weights, I'm going with the source.

        # [*, C_hidden]
        s_initial = self.relu(s_initial)
        s_initial = self.input_projection(s_initial)
        s = self.relu(s)
        s = self.input_projection_1(s)
        s = s + s_initial

        for ls in self.resblocks:
            init_s = s
            for l in ls:
              s = l(self.relu(s)) 
            s = s + init_s

        s = self.relu(s)

        # [*, no_angles * 2]
        s = self.unnormalized_angles(s)

        # [*, no_angles, 2]
        s = s.view(s.shape[:-1] + (-1, 2))

        unnormalized_s = s
        norm_denom = torch.sqrt(
            torch.clamp(
                torch.sum(s**2, dim=-1, keepdim=True),
                min=self.eps,
            )
        )
        s = s / norm_denom

        return unnormalized_s, s
class InvariantPointAttention(nn.Module):
    """
    Implements Algorithm 22.
    """

    def __init__(
        self,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        no_qk_points: int,
        no_v_points: int,
        inf: float = 1e5,
        eps: float = 1e-8,
        is_multimer: bool = False,
    ):
        """
        Args:
            c_s:
                Single representation channel dimension
            c_z:
                Pair representation channel dimension
            c_hidden:
                Hidden channel dimension
            no_heads:
                Number of attention heads
            no_qk_points:
                Number of query/key points to generate
            no_v_points:
                Number of value points to generate
        """
        super(InvariantPointAttention, self).__init__()

        self.c_s = c_s
        self.c_z = c_z
        self.c_hidden = c_hidden
        self.no_heads = no_heads
        self.no_qk_points = no_qk_points
        self.no_v_points = no_v_points
        self.inf = inf
        self.eps = eps
        self.is_multimer = is_multimer

        # These linear layers differ from their specifications in the
        # supplement. There, they lack bias and use Glorot initialization.
        # Here as in the official source, they have bias and use the default
        # Lecun initialization.
        if not self.is_multimer:
            hc = self.c_hidden * self.no_heads
            self.q_scalar = nn.Linear(self.c_s, hc, bias=(not is_multimer))
            self.kv_scalar = nn.Linear(self.c_s, 2 * hc)

            hpq = self.no_heads * self.no_qk_points * 3
            self.q_point_local = nn.Linear(self.c_s, hpq)

            hpkv = self.no_heads * (self.no_qk_points + self.no_v_points) * 3
            self.kv_point_local = nn.Linear(self.c_s, hpkv)

            # hpv = self.no_heads * self.no_v_points * 3

        else:
            raise NotImplementedError("multimer not implemented yet")
            # hc = self.c_hidden * self.no_heads
            # self.q_scalar = nn.Linear(self.c_s, hc, bias=(not is_multimer))
            # self.q_point_local = PointProjection(
            #     self.c_s, self.no_qk_points, self.no_heads
            # )

            # self.linear_k = nn.Linear(self.c_s, hc, bias=False)
            # self.linear_v = nn.Linear(self.c_s, hc, bias=False)
            # self.linear_k_points = PointProjection(
            #     self.c_s,
            #     self.no_qk_points,
            #     self.no_heads,
            # )

            # self.linear_v_points = PointProjection(
            #     self.c_s,
            #     self.no_v_points,
            #     self.no_heads,
            # )
        self.attention_2d = nn.Linear(self.c_z, self.no_heads)

        self.trainable_point_weights = nn.Parameter(torch.zeros((no_heads)))
        ipa_point_weights_init_(self.trainable_point_weights)

        concat_out_dim = self.no_heads * (
            self.c_z + self.c_hidden + self.no_v_points * 4
        )
        self.output_projection = nn.Linear(concat_out_dim, self.c_s)

        self.softmax = nn.Softmax(dim=-1)
        self.softplus = nn.Softplus()

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        r: Union[Rigid, Rigid3Array],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            s:
                [*, N_res, C_s] single representation
            z:
                [*, N_res, N_res, C_z] pair representation
            r:
                [*, N_res] transformation object
            mask:
                [*, N_res] mask
        Returns:
            [*, N_res, C_s] single representation update
        """
        #######################################
        # Generate scalar and point activations
        #######################################

        # The following two blocks are equivalent
        # They're separated only to preserve compatibility with old AF weights
        if self.is_multimer:
            # [*, N_res, H * C_hidden]
            q = self.q_scalar(s)

            # [*, N_res, H, C_hidden]
            q = q.view(q.shape[:-1] + (self.no_heads, -1))

            # [*, N_res, H, P_qk]
            q_pts = self.q_point_local(s, r)
            # [*, N_res, H * C_hidden]
            k = self.linear_k(s)
            v = self.linear_v(s)

            # [*, N_res, H, C_hidden]
            k = k.view(k.shape[:-1] + (self.no_heads, -1))
            v = v.view(v.shape[:-1] + (self.no_heads, -1))

            # [*, N_res, H, P_qk, 3]
            k_pts = self.linear_k_points(s, r)

            # [*, N_res, H, P_v, 3]
            v_pts = self.linear_v_points(s, r)
        else:
            # [*, N_res, H * C_hidden]
            q = self.q_scalar(s)
            kv = self.kv_scalar(s)

            # [*, N_res, H, C_hidden]
            q = q.view(q.shape[:-1] + (self.no_heads, -1))

            # [*, N_res, H, 2 * C_hidden]
            kv = kv.view(kv.shape[:-1] + (self.no_heads, -1))

            # [*, N_res, H, C_hidden]
            k, v = torch.split(kv, self.c_hidden, dim=-1)

            # [*, N_res, H * P_q * 3]
            q_pts = self.q_point_local(s)

            # This is kind of clunky, but it's how the original does it
            # [*, N_res, H * P_q, 3]
            q_pts = torch.split(q_pts, q_pts.shape[-1] // 3, dim=-1)
            q_pts = torch.stack(q_pts, dim=-1)
            q_pts = r[..., None].apply(q_pts)

            # [*, N_res, H, P_q, 3]
            q_pts = q_pts.view(q_pts.shape[:-2] + (self.no_heads, self.no_qk_points, 3))

            # [*, N_res, H * (P_q + P_v) * 3]
            kv_pts = self.kv_point_local(s)

            # [*, N_res, H * (P_q + P_v), 3]
            kv_pts = torch.split(kv_pts, kv_pts.shape[-1] // 3, dim=-1)
            kv_pts = torch.stack(kv_pts, dim=-1)
            kv_pts = r[..., None].apply(kv_pts)

            # [*, N_res, H, (P_q + P_v), 3]
            kv_pts = kv_pts.view(kv_pts.shape[:-2] + (self.no_heads, -1, 3))

            # [*, N_res, H, P_q/P_v, 3]
            k_pts, v_pts = torch.split(
                kv_pts, [self.no_qk_points, self.no_v_points], dim=-2
            )

        ##########################
        # Compute attention scores
        ##########################
        # [*, N_res, N_res, H]
        b = self.attention_2d(z)

        # [*, H, N_res, N_res]
        a = torch.matmul(
            permute_final_dims(q, (1, 0, 2)),  # [*, H, N_res, C_hidden]
            permute_final_dims(k, (1, 2, 0)),  # [*, H, C_hidden, N_res]
        )
        a *= math.sqrt(1.0 / (3 * self.c_hidden))
        a += math.sqrt(1.0 / 3) * permute_final_dims(b, (2, 0, 1))

        if self.is_multimer:
            # [*, N_res, N_res, H, P_q, 3]
            pt_att = q_pts[..., None, :, :] - k_pts[..., None, :, :, :]
            # [*, N_res, N_res, H, P_q]
            pt_att = sum([c**2 for c in pt_att])
        else:
            # [*, N_res, N_res, H, P_q, 3]
            ######################################
            q_pts_t0 = q_pts.unsqueeze(-4)
            q_shape = q_pts_t0.shape
            q_pts_t0 = q_pts_t0.reshape([q_shape[0], q_shape[1], -1])
            k_pts_t0 = k_pts.unsqueeze(-5)
            k_shape = k_pts_t0.shape
            k_pts_t0 = k_pts_t0.reshape([k_shape[0], k_shape[1], -1])
            q_k = q_pts_t0 - k_pts_t0
            q_k = q_k ** 2
            q_k_shape = q_k.shape
            pt_att = q_k.reshape(q_k_shape[:2] + q_shape[-3:])
            #####################################
            pt_att = pt_att.permute(0, 4, 1, 2, 3)
            pt_att = torch.sum(pt_att, 1)

        head_weights = self.softplus(self.trainable_point_weights).view(
            *((1,) * len(pt_att.shape[:-2]) + (-1, 1))
        )
        head_weights = head_weights * math.sqrt(
            1.0 / (3 * (self.no_qk_points * 9.0 / 2))
        )
        ##############################
        pt_att_t0 = pt_att.permute(0, 3, 1, 2)
        head_weights_t0 = head_weights.permute(0, 3, 1, 2)
        pt_att_o = pt_att_t0 * head_weights_t0
        pt_att = pt_att_o.permute(0, 2,3, 1)
        ##############################

        # [*, N_res, N_res, H]
        pt_att = torch.sum(pt_att, dim=-1) * (-0.5)
        # [*, N_res, N_res]
        square_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
        square_mask = self.inf * (square_mask - 1)

        # [*, H, N_res, N_res]
        pt_att = permute_final_dims(pt_att, (2, 0, 1))
        a = a + pt_att
        a = a + square_mask.unsqueeze(-3)
        a = self.softmax(a)

        ################
        # Compute output
        ################
        # [*, N_res, H, C_hidden]
        o = torch.matmul(a, v.transpose(-2, -3).to(dtype=a.dtype)).transpose(-2, -3)

        # [*, N_res, H * C_hidden]
        o = flatten_final_dims(o, 2)

        # As DeepMind explains, this manual matmul ensures that the operation
        # happens in float32.
        if self.is_multimer:
            # [*, N_res, H, P_v]
            o_pt = v_pts * permute_final_dims(a, (1, 2, 0)).unsqueeze(-1)
            o_pt = o_pt.sum(dim=-3)

            # [*, N_res, H, P_v]
            o_pt = r[..., None, None].apply_inverse_to_point(o_pt)

            # [*, N_res, H * P_v, 3]
            o_pt = o_pt.reshape(o_pt.shape[:-2] + (-1,))

            # [*, N_res, H * P_v]
            o_pt_norm = o_pt.norm(self.eps)
        else:
            # [*, H, 3, N_res, P_v]
            ###################################
            a1 = a[..., None, :, :, None]
            a1 = a1.permute(0, 1, 2, 4, 3)
            b = permute_final_dims(v_pts, (1, 3, 0, 2))[..., None, :, :]
            b = b.permute(0, 1, 2, 4, 3)
            c = a1 * b
            o_pt = torch.sum(c, -1)
            ###################################

            # [*, N_res, H, P_v, 3]
            o_pt = permute_final_dims(o_pt, (2, 0, 3, 1))
            o_pt = r[..., None, None].invert_apply(o_pt)

            # [*, N_res, H * P_v]
            o_pt_norm = flatten_final_dims(
                torch.sqrt(torch.sum(o_pt**2, dim=-1) + self.eps), 2
            )

            # [*, N_res, H * P_v, 3]
            o_pt = o_pt.reshape(*o_pt.shape[:-3], -1, 3)

        # [*, N_res, H, C_z]
        o_pair = torch.matmul(a.transpose(-2, -3), z.to(dtype=a.dtype))

        # [*, N_res, H * C_z]
        o_pair = flatten_final_dims(o_pair, 2)

        # [*, N_res, C_s]
        if self.is_multimer:
            s = self.output_projection(
                torch.cat((o, *o_pt, o_pt_norm, o_pair), dim=-1).to(dtype=z.dtype)
            )
        else:
            s = self.output_projection(
                torch.cat(
                    (o, *torch.unbind(o_pt, dim=-1), o_pt_norm, o_pair), dim=-1
                ).to(dtype=z.dtype)
            )

        return s

class FoldIteration(nn.Module):
  def __init__(self, config, global_config, a_dim):
    super().__init__()
    self.c = config
    dim = a_dim
    self.dim = dim
    self.gc = global_config
    # self.invariant_point_attention = IPABlock(config, dim=a_dim)
    # self.affine_update = nn.Linear(a_dim, 6)

    ff_mult = 1
    ff_num_layers = 3          # in the paper, they used 3 layer transition (feedforward) block
    post_norm = True           # in the paper, they used post-layernorm - offering pre-norm as well
    post_attn_dropout = self.c['dropout']
    post_ff_dropout = self.c['dropout']

    self.post_norm = post_norm

    self.attention_layer_norm = nn.LayerNorm(dim)
    # self.invariant_point_attention = InvariantPointAttention(config, a_dim = dim, pairwise_repr_dim=128)
    self.invariant_point_attention = InvariantPointAttention(c_s=dim, 
                                                             c_z=128, 
                                                             c_hidden=self.c['num_scalar_qk'], 
                                                             no_heads=self.c['num_head'], 
                                                             no_qk_points=self.c['num_point_qk'], 
                                                             no_v_points=self.c['num_point_v'])
    self.post_attn_dropout = nn.Dropout(post_attn_dropout)

    self.transition_layer_norm = nn.LayerNorm(dim)
    # self.transition = FeedForward(dim, mult = ff_mult, num_layers = ff_num_layers)
    self.transition = nn.Linear(dim, self.c['num_channel'])
    self.transition_1 = nn.Linear(dim, self.c['num_channel'])
    self.transition_2 = nn.Linear(dim, self.c['num_channel'])
    

    self.post_ff_dropout = nn.Dropout(post_ff_dropout)

    self.affine_update = nn.Linear(dim, 6)
    assert(self.c['sidechain']['num_residual_block'] == 2)
    self.rigid_sidechain = AngleResnet(a_dim, self.c['sidechain']['num_channel'], self.c['sidechain']['num_residual_block'], 14, 1e-6)
    self.trans_scale_factor = self.c['position_scale']
    self.default_frames = None
    self.group_idx = None
    self.atom_mask = None
    self.lit_positions = None
    self.relu = nn.ReLU()


  def _init_residue_constants(self, float_dtype: torch.dtype, device: torch.device):
      if self.default_frames is None:
          self.default_frames = torch.tensor(
              restype_rigid_group_default_frame,
              dtype=float_dtype,
              device=device,
              requires_grad=False,
          )
      if self.group_idx is None:
          self.group_idx = torch.tensor(
              restype_atom14_to_rigid_group,
              device=device,
              requires_grad=False,
          )
      if self.atom_mask is None:
          self.atom_mask = torch.tensor(
              restype_atom14_mask,
              dtype=float_dtype,
              device=device,
              requires_grad=False,
          )
      if self.lit_positions is None:
          self.lit_positions = torch.tensor(
              restype_atom14_rigid_group_positions,
              dtype=float_dtype,
              device=device,
              requires_grad=False,
          )

  def torsion_angles_to_frames(
      self, r: Union[Rigid, Rigid3Array], alpha: torch.Tensor, f
  ):
      # Lazily initialize the residue constants on the correct device
      self._init_residue_constants(alpha.dtype, alpha.device)
      # Separated purely to make testing less annoying
      return torsion_angles_to_frames(r, alpha, f, self.default_frames)
  def frames_and_literature_positions_to_atom14_pos(
          self, r: Union[Rigid, Rigid3Array], f  # [*, N, 8]  # [*, N]
    ):
        # Lazily initialize the residue constants on the correct device
        if type(r) == Rigid:
            self._init_residue_constants(r.get_rots().dtype, r.get_rots().device)
        elif type(r) == Rigid3Array:
            self._init_residue_constants(r.dtype, r.device)
        else:
            raise ValueError("Unknown rigid type")
        return frames_and_literature_positions_to_atom14_pos(
            r,
            f,
            self.default_frames,
            self.group_idx,
            self.atom_mask,
            self.lit_positions,
        )

  def forward(self, single_repr, mask, pairwise_repr, init_act, aatype, rigids):
    x = single_repr

    post_norm = self.post_norm
    # if not hasattr(self, 'transition_built'):
    #    self.transition_built = True
    #    self.transition0 = nn.Linear(self.dim, self.c['num_channel'])
    #    self.transition0.weight = nn.Parameter(self.transition.weight.clone())
    #    he_normal_init_(self.transition0.weight)
    #    self.transition1 = nn.Linear(self.dim, self.c['num_channel'])
    #    self.transition1.weight = nn.Parameter(self.transition.weight.clone())
    #    final_init_(self.transition1.weight)

    attn_input = x if post_norm else self.attention_layer_norm(x)
    # x = self.invariant_point_attention(        
    #     single_repr,
    #     mask = mask,
    #     pairwise_repr = pairwise_repr,
    #     rotations = rotations,
    #     translations = translations) + x
    x = self.invariant_point_attention(        
        s=x,
        mask = mask,
        z = pairwise_repr,
        r=rigids) + x
    check_tensor(x, 'ipa')
    x = self.post_attn_dropout(x)
    x = self.attention_layer_norm(x) if post_norm else x
    check_tensor(x, 'attention layer norm')

    ff_input = x if post_norm else self.transition_layer_norm(x)
    for i, l in enumerate([self.transition, self.transition_1, self.transition_2]):
      ff_input = l(ff_input)
      if i < self.c['num_layer_in_transition'] - 1:
        ff_input = self.relu(ff_input)
    x = ff_input + x
    check_tensor(x, 'transition')
    x = self.post_ff_dropout(x)
    x = self.transition_layer_norm(x) if post_norm else x
    check_tensor(x, 'transition layer norm')

    rigids = rigids.compose_q_update_vec(self.affine_update(x))
    backb_to_global = Rigid(
        Rotation(
            rot_mats=rigids.get_rots().get_rot_mats(), 
            quats=None
        ),
        rigids.get_trans(),
    )

    backb_to_global = backb_to_global.scale_translation(
        self.trans_scale_factor
    )

    # [*, N, 7, 2]
    unnormalized_angles, angles = self.rigid_sidechain(x, init_act)

    all_frames_to_global = self.torsion_angles_to_frames(
        backb_to_global,
        angles,
        aatype,
    )

    pred_xyz = self.frames_and_literature_positions_to_atom14_pos(
        all_frames_to_global,
        aatype,
    )

    scaled_rigids = rigids.scale_translation(self.trans_scale_factor)
    
    preds = {
        "frames": scaled_rigids.to_tensor_7(),
        "sidechain_frames": all_frames_to_global.to_tensor_4x4(),
        "unnormalized_angles": unnormalized_angles,
        "angles": angles,
        "positions": pred_xyz,
    }

    # update quaternion and translation

    # quaternion_update, translation_update = self.affine_update(single_repr).chunk(2, dim = -1)
    # quaternion_update = F.pad(quaternion_update, (1, 0), value = 1.)

    # quaternions = quaternion_multiply(quaternions, quaternion_update)
    # translations = translations + torch.einsum('b n c, b n c r -> b n r', translation_update, rotations)
    # sc = MultiRigidSidechain(self.c['sidechain'], self.gc)(
    #     quaternions, [x, init_act], aatype)


    
  
    return x, preds, rigids
def dict_multimap(fn, dicts):
    first = dicts[0]
    new_dict = {}
    for k, v in first.items():
        all_v = [d[k] for d in dicts]
        if type(v) is dict:
            new_dict[k] = dict_multimap(fn, all_v)
        else:
            # when bs = 1, returns [...] rather than [1, ...]
            new_dict[k] = fn(all_v) if len(all_v) > 1 else all_v[0]

    return new_dict

class StructureModule(nn.Module):
  def __init__(self, config, global_config):
    super().__init__()
    self.c = config
    self.gc = global_config
    self.a_dim = config['num_channel']
    self.fold_iteration = FoldIteration(config, global_config, self.a_dim)
    self.num_layer = config['num_layer']
    self.single_layer_norm = nn.LayerNorm(self.a_dim, elementwise_affine=True, bias=True)
    self.initial_projection = nn.Linear(self.a_dim, self.c['num_channel'])
    self.pair_layer_norm = nn.LayerNorm(128, elementwise_affine=True, bias=True)



  
  def forward(self, representation, batch):
    sequence_mask = batch['seq_mask']
    single_repr = representation['single']
    pairwise_repr = representation['pair']
    # single_repr = torch.unsqueeze(single_repr, dim=0)
    # pairwise_repr = torch.unsqueeze(pairwise_repr, dim=0)
    single_repr = self.single_layer_norm(single_repr)
    initial_act = single_repr
    single_repr = self.initial_projection(single_repr)

    pairwise_repr = self.pair_layer_norm(pairwise_repr)
    ret = {}
    rigids = Rigid.identity(
            single_repr.shape[:-1], 
            single_repr.dtype, 
            single_repr.device, 
            self.training,
            fmt="quat",
    )
    outputs = []
    for i in range(self.num_layer):

      single_repr, pred, rigids = self.fold_iteration(
          single_repr,
          sequence_mask,
          pairwise_repr,
          initial_act,
          batch['aatype'],
          rigids,
      )
      outputs.append(pred)
    outputs = dict_multimap(torch.stack, outputs)

    ret['representations'] = {'structure_module': single_repr}

    # ret['traj'] = quaternions * jnp.array([1.] * 4 +
    #                                            [self.c['position_scale']] * 3)

    # ret['sidechains'] = outputs

    # atom14_pred_positions = r3.vecs_to_tensor(outputs['positions'])[-1]
    ret['final_atom14_positions'] = outputs['positions'][-1]  # (N, 14, 3)
    ret['final_atom14_mask'] = batch['atom14_atom_exists']  # (N, 14)

    atom37_pred_positions = atom14_to_atom37(outputs['positions'][-1],  # (N, 37, 3)
                                                      batch)
    # atom37_pred_positions *= batch['atom37_atom_exists'][:, :, None]
    # ret['final_atom_positions'] = atom37_pred_positions  # (N, 37, 3)

    ret['final_atom_mask'] = batch['atom37_atom_exists']  # (N, 37)
    # ret['final_affines'] = ret['traj'][-1]
    ret['final_atom_positions'] = atom37_pred_positions
    return ret
    



    pass