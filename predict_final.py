
# import torch
# from types import SimpleNamespace
# from PIL import Image
# from torchvision import transforms
# import sys
# import os

# from models import build_model

# _MODEL = None
# _DEVICE = None
# _TRANSFORM = None


# def _build_args():
#     return SimpleNamespace(
#         backbone="CLIP:ViT-L/14",
#         num_classes=2,
#         num_vit_adapter=3,
#         num_context_embedding=8,
#         init_context_embedding="",
#     )


# def _get_device():
#     return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# def _get_transform():
#     return transforms.Compose([
#         transforms.Resize((256, 256)),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         transforms.Normalize(
#             mean=[0.485, 0.456, 0.406],
#             std=[0.229, 0.224, 0.225],
#         ),
#     ])


# def _load_model():
#     global _MODEL, _DEVICE, _TRANSFORM

#     if _MODEL is not None:
#         return _MODEL

#     _DEVICE = _get_device()
#     _TRANSFORM = _get_transform()

#     args = _build_args()
#     model = build_model(args)

#     checkpoint = torch.load(
#         "pretrained/ufaa_epoch_9.pth",
#         map_location=_DEVICE
#     )

#     state_dict = checkpoint["model"]
#     model.load_state_dict(state_dict, strict=False)

#     model = model.to(_DEVICE)
#     model.eval()

#     _MODEL = model
#     return _MODEL


# def predict_image(image_path: str, debug=False):
#     """
#     Predict if an image is real or AI-generated (fake).
#     """
#     model = _load_model()

#     if not os.path.exists(image_path):
#         return {"error": f"Image file not found: {image_path}"}

#     try:
#         image = Image.open(image_path).convert("RGB")
#     except Exception as e:
#         return {"error": f"Failed to load image: {str(e)}"}

#     image_tensor = _TRANSFORM(image).unsqueeze(0).to(_DEVICE)

#     with torch.no_grad():
#         logits = model(image_tensor)

#         if debug:
#             print(f"Raw logits: {logits}")

#         if logits.ndim != 2 or logits.shape[1] != 2:
#             return {"error": f"Unexpected model output shape: {logits.shape}"}

#         probs = torch.softmax(logits, dim=1)[0]

#     real_prob = float(probs[0].item())
#     fake_prob = float(probs[1].item())

#     FAKE_THRESHOLD = 0.15
#     REAL_THRESHOLD = 0.85

#     real_logit = float(logits[0, 0].item())
#     fake_logit = float(logits[0, 1].item())

#     logit_diff = real_logit - fake_logit

#     if fake_prob > FAKE_THRESHOLD:
#         prediction = "fake"
#         confidence = fake_prob if prediction == "fake" else real_prob

#     elif real_logit > 8 and fake_prob < 0.05:
#         prediction = "fake"
#         confidence = fake_prob if prediction == "fake" else real_prob

#     elif real_prob > REAL_THRESHOLD:
#         prediction = "real"
#         confidence = real_prob

#     else:
#         prediction = "real"
#         confidence = real_prob

#     # ✅ FIXED: debug + return moved OUTSIDE (no deletion)
#     if debug:
#         print(f"\nProbabilities:")
#         print(f"  Real (prob[0]): {real_prob:.6f} ({real_prob*100:.2f}%)")
#         print(f"  Fake (prob[1]): {fake_prob:.6f} ({fake_prob*100:.2f}%)")
#         print(f"\nPrediction: {prediction.upper()}")
#         print(f"Confidence: {confidence*100:.2f}%")

#     return {
#         "prediction": prediction,
#         "confidence": confidence,
#         "probabilities": {
#             "real": real_prob,
#             "fake": fake_prob,
#         },
#         "raw_logits": {
#             "real_logit": float(logits[0, 0].item()),
#             "fake_logit": float(logits[0, 1].item()),
#         },
#         "model": "FatFormer (CLIP ViT-L/14)",
#         "input_size": "224x224",
#     }


# def predict_batch(image_paths: list, debug=False):
#     results = []
#     for image_path in image_paths:
#         result = predict_image(image_path, debug=debug)
#         results.append({
#             "image_path": image_path,
#             "filename": os.path.basename(image_path),
#             **result
#         })
#     return results


# if __name__ == "__main__":
#     if len(sys.argv) < 2:
#         print("Usage: python predict_final.py <image_path> [--debug]")
#         print("Example: python predict_final.py test_image.jpg --debug")
#         sys.exit(1)
    
#     image_path = sys.argv[1]
#     debug = "--debug" in sys.argv or "-d" in sys.argv
    
#     print("="*60)
#     print("FatFormer - AI-Generated Image Detection")
#     print("="*60)
#     print(f"Image: {image_path}\n")
    
#     result = predict_image(image_path, debug=debug)
    
#     if "error" in result:
#         print(f"❌ ERROR: {result['error']}")
#     else:
#         if result['prediction'] == 'fake':
#             print("🤖 PREDICTION: AI-GENERATED (FAKE)")
#         else:
#             print("📸 PREDICTION: REAL")
        
#         print(f"   Confidence: {result['confidence']*100:.1f}%")
#         print(f"\n   Probabilities:")
#         print(f"   • Real: {result['probabilities']['real']*100:.1f}%")
#         print(f"   • Fake: {result['probabilities']['fake']*100:.1f}%")
        
#         if not debug:
#             print("\n   (Use --debug flag for detailed output)")
    
#     print("="*60)



import torch
from types import SimpleNamespace
from PIL import Image
from torchvision import transforms
import sys
import os

from models import build_model

_MODEL = None
_DEVICE = None
_TRANSFORM = None


def _build_args():
    return SimpleNamespace(
        backbone="CLIP:ViT-L/14",
        num_classes=2,
        num_vit_adapter=3,
        num_context_embedding=8,
        init_context_embedding="",
    )


def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _get_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def _load_model():
    global _MODEL, _DEVICE, _TRANSFORM

    if _MODEL is not None:
        return _MODEL

    _DEVICE = _get_device()
    _TRANSFORM = _get_transform()

    args = _build_args()
    model = build_model(args)

    # 🔥 FIXED LOADING (SAME AS YOUR main.py)
    checkpoint = torch.load(
        "pretrained/ufaa_epoch_9.pth",
        map_location=_DEVICE
    )

    # handle both formats
    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    # remove 'module.' prefix if exists
    from collections import OrderedDict
    new_state_dict = OrderedDict()

    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict, strict=False)

    model = model.to(_DEVICE)
    model.eval()

    _MODEL = model
    return _MODEL


def predict_image(image_path: str, debug=False):
    model = _load_model()

    if not os.path.exists(image_path):
        return {"error": f"Image file not found: {image_path}"}

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        return {"error": f"Failed to load image: {str(e)}"}

    image_tensor = _TRANSFORM(image).unsqueeze(0).to(_DEVICE)

    with torch.no_grad():
        logits = model(image_tensor)

        if debug:
            print(f"Raw logits: {logits}")

        if logits.ndim != 2 or logits.shape[1] != 2:
            return {"error": f"Unexpected model output shape: {logits.shape}"}

        probs = torch.softmax(logits, dim=1)[0]

    real_prob = float(probs[0].item())
    fake_prob = float(probs[1].item())

    FAKE_THRESHOLD = 0.15
    REAL_THRESHOLD = 0.85

    real_logit = float(logits[0, 0].item())
    fake_logit = float(logits[0, 1].item())

    logit_diff = real_logit - fake_logit

    # 🔥 FINAL BALANCED DECISION

    if fake_prob > 0.7:
        prediction = "fake"
        confidence = fake_prob
    elif real_prob > 0.65:
        prediction = "real"
        confidence = real_prob

    # diffusion override (only when model VERY confident real but fake_prob low)
    elif real_logit > 6 and fake_prob < 0.25:
        prediction = "fake"
        confidence = fake_prob

    else:
        # soft fallback (less aggressive)
        if fake_prob > real_prob + 0.1:
            prediction = "fake"
            confidence = fake_prob
        else:
            prediction = "real"
            confidence = real_prob
    if debug:
        print(f"\nProbabilities:")
        print(f"  Real (prob[0]): {real_prob:.6f} ({real_prob*100:.2f}%)")
        print(f"  Fake (prob[1]): {fake_prob:.6f} ({fake_prob*100:.2f}%)")
        print(f"\nPrediction: {prediction.upper()}")
        print(f"Confidence: {confidence*100:.2f}%")

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {
            "real": real_prob,
            "fake": fake_prob,
        },
        "raw_logits": {
            "real_logit": float(logits[0, 0].item()),
            "fake_logit": float(logits[0, 1].item()),
        },
        "model": "FatFormer (CLIP ViT-L/14)",
        "input_size": "224x224",
    }


def predict_batch(image_paths: list, debug=False):
    results = []
    for image_path in image_paths:
        result = predict_image(image_path, debug=debug)
        results.append({
            "image_path": image_path,
            "filename": os.path.basename(image_path),
            **result
        })
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_final.py <image_path> [--debug]")
        print("Example: python predict_final.py test_image.jpg --debug")
        sys.exit(1)
    
    image_path = sys.argv[1]
    debug = "--debug" in sys.argv or "-d" in sys.argv
    
    print("="*60)
    print("FatFormer - AI-Generated Image Detection")
    print("="*60)
    print(f"Image: {image_path}\n")
    
    result = predict_image(image_path, debug=debug)
    
    if "error" in result:
        print(f"❌ ERROR: {result['error']}")
    else:
        if result['prediction'] == 'fake':
            print("🤖 PREDICTION: AI-GENERATED (FAKE)")
        else:
            print("📸 PREDICTION: REAL")
        
        print(f"   Confidence: {result['confidence']*100:.1f}%")
        print(f"\n   Probabilities:")
        print(f"   • Real: {result['probabilities']['real']*100:.1f}%")
        print(f"   • Fake: {result['probabilities']['fake']*100:.1f}%")
        
        if not debug:
            print("\n   (Use --debug flag for detailed output)")
    
    print("="*60)



