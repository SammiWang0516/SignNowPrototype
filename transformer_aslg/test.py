import torch
ckpt = torch.load("/Users/chloy/Documents/speech_to_ASL/transformer_aslg_test/results/transformer_model.pt", map_location="cpu")
print(type(ckpt))
if isinstance(ckpt, dict):
    print(ckpt.keys())