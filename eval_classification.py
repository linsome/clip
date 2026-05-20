import argparse
from tqdm import tqdm
import torch
from transformers import CLIPProcessor, CLIPModel
from dataset import ImagenetteDataset


def build_prompts(labels, templated: bool):
    if templated:
        return [f"a photo of a {lbl}" for lbl in labels]
    return labels


def evaluate(txt_path, base_img_dir, model_dir, templated):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    dataset = ImagenetteDataset(txt_path, base_img_dir)
    class_texts = list(dataset.id2label.values())

    model = CLIPModel.from_pretrained(model_dir).to(device)
    processor = CLIPProcessor.from_pretrained(model_dir)

    correct = 0
    total = len(dataset)
    
    prompts = build_prompts(class_texts, templated)

    with torch.no_grad():
        for i in tqdm(range(total), desc="Evaluating"):
            image, true_label, _ = dataset[i]

            inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True).to(model.device)
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)

            # for a single image, take the first row
            pred_idx = int(probs[0].argmax().item())
            pred_label = class_texts[pred_idx]

            if pred_label == true_label:
                correct += 1

    accuracy = correct / total if total > 0 else 0.0
    print(f"Total: {total}, Correct: {correct}, Accuracy: {accuracy:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Zero-shot CLIP evaluation on Imagenette val set")
    parser.add_argument('--txt_path', type=str, default='./DATA/imagenette2/val.txt')
    parser.add_argument('--base_img_dir', type=str, default='./DATA/imagenette2')
    parser.add_argument('--model_dir', type=str, default='./clip')
    parser.add_argument('--templated', action='store_true', help='Use templated prompts (e.g., "a photo of a {label}")')
    args = parser.parse_args()

    evaluate(args.txt_path, args.base_img_dir, args.model_dir, args.templated)


if __name__ == '__main__':
    main()
