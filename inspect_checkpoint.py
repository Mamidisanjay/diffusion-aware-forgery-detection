
import torch

# 🔥 Your model path already set
PATH = r"C:\Users\mjnsa\Downloads\FatFormer-main (3)\FatFormer-main\pretrained\ufaa_epoch_9.pth"

def inspect_checkpoint(path):
    print("="*60)
    print(f"Loading checkpoint: {path}")
    print("="*60)

    try:
        ckpt = torch.load(path, map_location="cpu")
    except Exception as e:
        print(f"❌ Failed to load: {e}")
        return

    print("\n📦 TYPE:")
    print(type(ckpt))

    if isinstance(ckpt, dict):
        print("\n🔑 TOP-LEVEL KEYS:")
        for key in ckpt.keys():
            print(f"  - {key}")

        # Detect correct state_dict
        if "model" in ckpt:
            print("\n✅ Found 'model' key")
            state_dict = ckpt["model"]
        else:
            print("\n⚠️ No 'model' key → using checkpoint directly")
            state_dict = ckpt
    else:
        print("\n⚠️ Not a dict → likely TorchScript model")
        return

    print("\n🧠 SAMPLE PARAMETERS:")
    for i, (k, v) in enumerate(state_dict.items()):
        print(f"{k} → shape: {tuple(v.shape)}")
        if i >= 10:
            print("... (truncated)")
            break

    print("\n📊 TOTAL PARAMETERS:")
    total = sum(p.numel() for p in state_dict.values())
    print(f"{total:,}")

    print("\n🔎 CLASSIFIER HEAD:")
    for k, v in state_dict.items():
        if "head" in k or "fc" in k or "classifier" in k:
            print(f"{k} → shape: {tuple(v.shape)}")

    print("\n✅ Done.")
    print("="*60)


if __name__ == "__main__":
    inspect_checkpoint(PATH)

