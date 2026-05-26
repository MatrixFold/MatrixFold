import os

af2_attn_i8 = (os.environ.get('AF2_INT8') == '1')

if af2_attn_i8:
  quan_map = {
    "msa_row_attention_with_pair_bias": True,             # noextra: 48*1, extra: 4*16(each msa_row_attention_with_pair_bias call 16 times Gating attn)
    "msa_column_attention": True,                         # noextra: 48*1, extra: 0(MSA_Global_COL)
    "triangle_attention_starting_node": True,             # noextra: 48*2, extra: 4*2
    "triangle_attention_ending_node": True,
    "template_embedding_triangle_attention_starting_node": True,                     #
    "template_embedding_triangle_attention_ending_node": True,                       # noextra: 48*2, extra: 4*2
  }
else:
  quan_map = {
    "msa_row_attention_with_pair_bias": False, 
    "msa_column_attention": False,
    "triangle_attention_starting_node": False,
    "triangle_attention_ending_node": False,
    "template_embedding_triangle_attention_starting_node": False,                     #
    "template_embedding_triangle_attention_ending_node": False,  
  }
