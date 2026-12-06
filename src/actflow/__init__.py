"""actflow: Activation Flow (ActFlow) on locked (sandbagging) models.

Read README.md first. Layer index l = 0..n_layers-1 (0..27 on Qwen2.5-7B) is the block whose OUTPUT we read or edit;
a tail from layer l runs blocks l+1..n_layers-1, the final norm and the head.
"""
