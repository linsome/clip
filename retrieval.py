import argparse
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


def get_image_paths(root_dir):
    root = Path(root_dir)
    image_paths = sorted([str(p) for p in root.rglob('*.jpg')])
    if not image_paths:
        raise FileNotFoundError(f'No JPG images found under {root_dir}')
    return image_paths


def build_index(image_paths, model, processor, device, batch_size=32):
    all_embeddings = []

    model.eval()
    with torch.no_grad():
        for start in tqdm(range(0, len(image_paths), batch_size), desc='Building index'):
            end = min(start + batch_size, len(image_paths))
            batch_paths = image_paths[start:end]
            images = [Image.open(p).convert('RGB') for p in batch_paths]

            inputs = processor(images=images, return_tensors='pt', padding=True).to(device)
            emb_output = model.get_image_features(**inputs)
            emb = emb_output.pooler_output
            emb = F.normalize(emb, dim=1)
            all_embeddings.append(emb.cpu())

    return torch.cat(all_embeddings, dim=0)


def save_index(cache_path, image_paths, embeddings):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'image_paths': image_paths, 'embeddings': embeddings}, cache_path)
    print(f'Saved index to {cache_path}')


def load_index(cache_path):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f'Index file not found: {cache_path}')
    data = torch.load(cache_path, map_location='cpu')
    return data['image_paths'], data['embeddings']


def search(query, image_paths, image_embeddings, model, processor, device, top_k=5):
    model.eval()
    with torch.no_grad():
        inputs = processor(text=[query], return_tensors='pt', padding=True).to(device)
        text_output = model.get_text_features(**inputs)
        text_embedding = text_output.pooler_output
        text_embedding = F.normalize(text_embedding, dim=1)

        scores = (image_embeddings.to(device) @ text_embedding.T).squeeze(1)
        top_scores, top_indices = torch.topk(scores, min(top_k, len(image_paths)))

    return [(image_paths[int(idx)], float(top_scores[i])) for i, idx in enumerate(top_indices)]


def plot_results(results, output_path, ncols=5, figsize=(20, 4)):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_images = len(results)
    nrows = math.ceil(n_images / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for ax in axes[n_images:]:
        ax.axis('off')

    for ax, (path, score) in zip(axes, results):
        image = Image.open(path).convert('RGB')
        ax.imshow(image)
        ax.set_title(f'{Path(path).name}\n{score:.4f}', fontsize=8)
        ax.axis('off')

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f'Saved result image to {output_path}')


def run_demo(image_root, model_dir, cache_path, output_dir, batch_size, top_k):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    model = CLIPModel.from_pretrained(model_dir).to(device)
    processor = CLIPProcessor.from_pretrained(model_dir)

    try:
        image_paths, image_embeddings = load_index(cache_path)
        print(f'Loaded cached index with {len(image_paths)} images')
    except FileNotFoundError:
        print('Cache not found, building index from images...')
        image_paths = get_image_paths(image_root)
        image_embeddings = build_index(image_paths, model, processor, device, batch_size)
        save_index(cache_path, image_paths, image_embeddings)

    if isinstance(image_embeddings, torch.Tensor):
        image_embeddings = image_embeddings.cpu()

    queries = [
        'a dog catching a frisbee in the air',
        'a person riding a bike on the street',
        'a plate of food on a table',
    ]

    for i, query in enumerate(queries, start=1):
        print(f'\nQuery {i}: {query}')
        results = search(query, image_paths, image_embeddings, model, processor, device, top_k=top_k)
        for rank, (path, score) in enumerate(results, start=1):
            print(f'{rank}. {Path(path).name}  score={score:.4f}')

        output_path = Path(output_dir) / f'retrieval_query_{i}.png'
        plot_results(results, output_path)


def main():
    parser = argparse.ArgumentParser(description='CLIP text-to-image retrieval for COCO validation images')
    parser.add_argument('--image_root', type=str, default='./DATA/coco/val2017', help='COCO image root directory')
    parser.add_argument('--model_dir', type=str, default='./clip', help='Local CLIP model directory')
    parser.add_argument('--cache_path', type=str, default='./DATA/coco/val2017/coco_clip_index.pt', help='Path to save/load the image embedding index')
    parser.add_argument('--output_dir', type=str, default='./results', help='Directory to save retrieval visualizations')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for feature extraction')
    parser.add_argument('--top_k', type=int, default=5, help='Number of images to retrieve')
    parser.add_argument('--build_index', action='store_true', help='Build or rebuild the image embedding index')
    parser.add_argument('--query', type=str, default=None, help='Run a single query instead of the demo')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(args.model_dir).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_dir)

    if args.build_index:
        image_paths = get_image_paths(args.image_root)
        image_embeddings = build_index(image_paths, model, processor, device, args.batch_size)
        save_index(args.cache_path, image_paths, image_embeddings)
        return

    try:
        image_paths, image_embeddings = load_index(args.cache_path)
    except FileNotFoundError:
        print('Index cache not found. Building it now...')
        image_paths = get_image_paths(args.image_root)
        image_embeddings = build_index(image_paths, model, processor, device, args.batch_size)
        save_index(args.cache_path, image_paths, image_embeddings)

    if isinstance(image_embeddings, torch.Tensor):
        image_embeddings = image_embeddings.cpu()

    if args.query:
        print(f'Query: {args.query}')
        results = search(args.query, image_paths, image_embeddings, model, processor, device, top_k=args.top_k)
        for rank, (path, score) in enumerate(results, start=1):
            print(f'{rank}. {Path(path).name}  score={score:.4f}')
        output_path = Path(args.output_dir) / 'retrieval_query.png'
        plot_results(results, output_path)
    else:
        run_demo(args.image_root, args.model_dir, args.cache_path, args.output_dir, args.batch_size, args.top_k)


if __name__ == '__main__':
    main()
