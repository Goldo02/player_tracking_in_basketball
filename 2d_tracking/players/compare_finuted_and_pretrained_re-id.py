import os
import cv2
import json
import argparse
import torch
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import sys

try:
	import onnxruntime as ort
except Exception:
	ort = None

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from detection import YoloDetector, RoiFilter
from video_utils import VideoProcessor
from re_id_wrapper import ReIDWrapper
from utils import BoundingBoxDetection


def ensure_dir(p):
	os.makedirs(p, exist_ok=True)


def normalize_embeddings(embeddings):
	arr = np.asarray(embeddings, dtype=np.float32)
	if arr.ndim == 1:
		arr = arr.reshape(1, -1)
	elif arr.ndim != 2:
		arr = arr.reshape(arr.shape[0], -1)
	norms = np.linalg.norm(arr, axis=1, keepdims=True)
	norms[norms == 0] = 1.0
	return arr / norms


def normalize_embedding(emb):
	return normalize_embeddings(emb)[0]


def cosine_similarity(a, b):
	a_norm = normalize_embedding(a)
	b_norm = normalize_embedding(b)
	return float(np.dot(a_norm, b_norm))


def extract_onnx_embedding(session, input_name, crop):
	# crop: BGR image
	crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
	crop_resized = cv2.resize(crop_rgb, (128, 256))
	arr = crop_resized.astype(np.float32) / 255.0
	# normalize using ImageNet stats
	mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
	std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
	arr = (arr - mean) / std
	# to CHW
	arr = np.transpose(arr, (2, 0, 1)).astype(np.float32)
	arr = np.expand_dims(arr, 0)

	ort_inputs = {input_name: arr}
	out = session.run(None, ort_inputs)
	emb = out[0]
	# flatten if needed and l2-normalize
	emb = emb.reshape(emb.shape[0], -1)
	emb = normalize_embeddings(emb)
	return emb[0]


def process_track(track_dir: str, output_base: str, pretrained_onnx: str, finetuned_weights: str, device: str = "cpu", max_frames: int | None = None):
	track_name = os.path.basename(os.path.normpath(track_dir))
	out_dir = os.path.join(output_base, f"crop_and_embedding_{track_name}")
	ensure_dir(out_dir)

	crops_dir = os.path.join(out_dir, "crops")
	ensure_dir(crops_dir)

	detector = YoloDetector("../../models/yolo_persons_detector.pt")

	# prepare ONNX session if available
	onnx_session = None
	onnx_input_name = None
	if ort is not None and os.path.exists(pretrained_onnx):
		try:
			onnx_session = ort.InferenceSession(pretrained_onnx, providers=["CPUExecutionProvider"])
			onnx_input_name = onnx_session.get_inputs()[0].name
			print(f"ONNX model loaded: {pretrained_onnx}")
		except Exception as e:
			print("Errore caricamento ONNX model:", e)
			onnx_session = None

	# prepare finetuned wrapper
	reid_wrapper = None
	if os.path.exists(finetuned_weights):
		reid_wrapper = ReIDWrapper(weights_path=finetuned_weights, device=device)
	else:
		print(f"Finetuned weights non trovate: {finetuned_weights}. Salterò estrazione finetuned.")

	metadata = []
	pretrained_embs = []
	finetuned_embs = []
	emb_id = 0

	# iterate videos in track_dir (mp4 files)
	video_files = sorted([f for f in os.listdir(track_dir) if f.lower().endswith(('.mp4', '.avi', '.mov'))])


	def iou(box_a, box_b):
		# boxes as [x1,y1,x2,y2]
		xa1, ya1, xa2, ya2 = box_a
		xb1, yb1, xb2, yb2 = box_b

		inter_x1 = max(xa1, xb1)
		inter_y1 = max(ya1, yb1)
		inter_x2 = min(xa2, xb2)
		inter_y2 = min(ya2, yb2)

		inter_w = max(0, inter_x2 - inter_x1)
		inter_h = max(0, inter_y2 - inter_y1)
		inter_area = inter_w * inter_h

		area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
		area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
		union = area_a + area_b - inter_area
		if union <= 0:
			return 0.0
		return inter_area / union


	def filter_overlaps(boxes, thresh=0.15):
		if not boxes:
			return []
		# sort by confidence desc
		sorted_boxes = sorted(boxes, key=lambda b: b.confidence if hasattr(b, 'confidence') else getattr(b, 'confidence', 0), reverse=True)
		keep = []
		for b in sorted_boxes:
			bx = [b.x1, b.y1, b.x2, b.y2]
			collided = False
			for k in keep:
				kx = [k.x1, k.y1, k.x2, k.y2]
				if iou(bx, kx) > thresh:
					collided = True
					break
			if not collided:
				keep.append(b)
		# keep original order? return as kept
		return keep

	for vname in tqdm(video_files, desc='Videos', unit='video'):
		video_path = os.path.join(track_dir, vname)
		print(f"Processing video: {video_path}")
		processor = VideoProcessor(video_path, window_name=vname, show_window=False)
		roi_filter = RoiFilter(vname)

		total_frames = None
		try:
			total_frames = int(processor.cap.get(cv2.CAP_PROP_FRAME_COUNT))
		except Exception:
			total_frames = None

		frame_pbar = tqdm(total=total_frames, desc=f"Frames {vname}", unit='fr')

		for idx, frame in processor:
			if max_frames is not None and idx > max_frames:
				break

			frame_pbar.update(1)

			if idx % 5 != 0:
				continue

			detections = detector.detect(frame)
			valid_boxes = roi_filter.filter(detections)
			# rimuovi detection sovrapposte (>15% IoU) mantenendo le più confidenti
			valid_boxes = filter_overlaps(valid_boxes, thresh=0.15)

			if not valid_boxes:
				continue

			# finetuned embeddings (batch)
			if reid_wrapper is not None:
				ft_emb_batch = reid_wrapper.extract_embeddings(frame, valid_boxes)
			else:
				ft_emb_batch = np.zeros((len(valid_boxes), 512))
			ft_emb_batch = normalize_embeddings(ft_emb_batch)

			# for each box save crop and compute pretrained emb
			for bi, box in enumerate(valid_boxes):
				x1, y1, x2, y2 = map(int, [box.x1, box.y1, box.x2, box.y2])
				crop = frame[y1:y2, x1:x2]
				if crop.size == 0:
					continue

				video_crop_dir = os.path.join(crops_dir, os.path.splitext(vname)[0])
				ensure_dir(video_crop_dir)
				crop_fname = f"{os.path.splitext(vname)[0]}_frame{idx:06d}_box{bi}.jpg"
				crop_path = os.path.join(video_crop_dir, crop_fname)
				cv2.imwrite(crop_path, crop)

				# pretrained ONNX
				if onnx_session is not None and onnx_input_name is not None:
					try:
						pre_emb = extract_onnx_embedding(onnx_session, onnx_input_name, crop)
					except Exception as e:
						print("ONNX embedding error:", e)
						pre_emb = np.zeros((512,))
				else:
					pre_emb = np.zeros((512,))
				pre_emb = normalize_embedding(pre_emb)

				pretrained_embs.append(pre_emb)

				# finetuned
				if reid_wrapper is not None and ft_emb_batch.shape[0] > bi:
					ft_emb = ft_emb_batch[bi]
				else:
					ft_emb = np.zeros((512,))
				finetuned_embs.append(normalize_embedding(ft_emb))

				metadata.append({
					"id": int(emb_id),
					"video": vname,
					"frame": int(idx),
					"box": [int(x1), int(y1), int(x2), int(y2)],
					"crop_path": os.path.relpath(crop_path),
					"embedding_index": len(pretrained_embs) - 1
				})
				emb_id += 1

		frame_pbar.close()
		processor.close()

	if pretrained_embs:
		pretrained_embs = np.stack([np.asarray(x, dtype=np.float32).reshape(-1) for x in pretrained_embs], axis=0)
	else:
		pretrained_embs = np.empty((0, 512), dtype=np.float32)
	pretrained_embs = normalize_embeddings(pretrained_embs)

	if finetuned_embs:
		finetuned_embs = np.stack([np.asarray(x, dtype=np.float32).reshape(-1) for x in finetuned_embs], axis=0)
	else:
		finetuned_embs = np.empty((0, 512), dtype=np.float32)
	finetuned_embs = normalize_embeddings(finetuned_embs)

	np.save(os.path.join(out_dir, "pretrained_embeddings.npy"), pretrained_embs)
	np.save(os.path.join(out_dir, "finetuned_embeddings.npy"), finetuned_embs)

	with open(os.path.join(out_dir, "metadata.json"), "w") as fh:
		json.dump(metadata, fh, indent=2)

	print(f"Salvate embeddings e crops in: {out_dir}")


def plot_tsne(emb_path: str, metadata_path: str, out_png: str, title: str = "tsne"):
	embs = np.load(emb_path)
	with open(metadata_path, 'r') as fh:
		metadata = json.load(fh)

	if embs.shape[0] == 0:
		print("Nessun embedding da plottare.")
		return

	# decide labels by video
	videos = [m['video'] for m in metadata]
	unique_v = sorted(list(set(videos)))
	color_map = {v: i for i, v in enumerate(unique_v)}
	labels = np.array([color_map[v] for v in videos])

	tsne = TSNE(n_components=2, random_state=42, perplexity=30)
	emb2 = tsne.fit_transform(embs)

	plt.figure(figsize=(8, 6))
	scatter = plt.scatter(emb2[:, 0], emb2[:, 1], c=labels, cmap='tab10', s=10)
	plt.title(title)
	plt.legend(handles=scatter.legend_elements()[0], labels=unique_v, bbox_to_anchor=(1.05, 1), loc='upper left')
	plt.tight_layout()
	plt.savefig(out_png)
	plt.close()
	print(f"TSNE salvato: {out_png}")


def create_rank_list_plot(embeddings_path: str, metadata_path: str, out_png: str, title: str, query_video: str | None = None, candidate_videos: list[str] | None = None, num_queries: int = 3, top_k: int = 5):
	embeddings = np.load(embeddings_path)
	with open(metadata_path, 'r') as fh:
		metadata = json.load(fh)

	if embeddings.shape[0] == 0:
		print("Nessun embedding disponibile per il rank list.")
		return

	normalized_embeddings = normalize_embeddings(embeddings)
	similarity_matrix = normalized_embeddings @ normalized_embeddings.T

	if candidate_videos is None:
		candidate_videos = ["out13.mp4", "out2.mp4", "out4.mp4"]
	if query_video is None:
		query_video = candidate_videos[0]

	query_candidates = [m for m in metadata if m.get('video') == query_video]
	if not query_candidates:
		print(f"Nessuna query trovata per il video {query_video}.")
		return

	rng = np.random.RandomState(42)
	if len(query_candidates) > num_queries:
		selected_indices = sorted(rng.choice(len(query_candidates), size=num_queries, replace=False))
		selected_queries = [query_candidates[i] for i in selected_indices]
	else:
		selected_queries = query_candidates[:num_queries]

	ncols = 2 + top_k
	fig, axes = plt.subplots(nrows=len(selected_queries), ncols=ncols, figsize=(3 * ncols, 3 * len(selected_queries)))
	if len(selected_queries) == 1:
		axes = axes.reshape(1, -1)

	for row_idx, query in enumerate(selected_queries):
		query_idx = int(query.get('embedding_index', query['id']))
		candidate_records = [m for m in metadata if m.get('video') in candidate_videos and m['id'] != query['id']]
		if not candidate_records:
			continue

		scores = []
		for candidate in candidate_records:
			candidate_idx = int(candidate.get('embedding_index', candidate['id']))
			sim_score = float(similarity_matrix[query_idx, candidate_idx])
			scores.append((sim_score, candidate))

		scores.sort(key=lambda x: x[0], reverse=True)
		top_results = scores[:top_k]

		query_path = os.path.abspath(query['crop_path']) if os.path.isabs(query['crop_path']) else os.path.join(os.getcwd(), query['crop_path'])
		query_img = cv2.imread(query_path)
		ax_query = axes[row_idx, 0]
		if query_img is not None:
			ax_query.imshow(cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB))
		else:
			ax_query.text(0.5, 0.5, 'Query image missing', ha='center', va='center')
		query_label = f"Query\nframe: {query['frame']}\nvideo: {query['video']}"
		ax_query.set_title(query_label)
		ax_query.axis('off')

		axes[row_idx, 1].axis('off')

		for col_idx, (score, result) in enumerate(top_results):
			ax = axes[row_idx, col_idx + 2]
			result_path = os.path.abspath(result['crop_path']) if os.path.isabs(result['crop_path']) else os.path.join(os.getcwd(), result['crop_path'])
			result_img = cv2.imread(result_path)
			if result_img is not None:
				ax.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
			else:
				ax.text(0.5, 0.5, 'Crop missing', ha='center', va='center')
			result_title = f"frame: {result['frame']}\nvideo: {result['video']}\ncost: {score:.2f}"
			ax.set_title(result_title)
			ax.axis('off')

		for ax in axes[row_idx, len(top_results) + 2:]:
			ax.axis('off')

	fig.suptitle(title, fontsize=12)
	fig.tight_layout(rect=[0, 0, 1, 0.98])
	fig.savefig(out_png, dpi=180, bbox_inches='tight')
	plt.close(fig)
	print(f"Rank list salvato: {out_png}")


def main():
	# Hardcoded configuration (remove CLI args as requested)
	TRACK_DIR = "../../dataset/tracking_02"
	OUTPUT = "./tmp_output"
	PRETRAINED = "../../models/yolo26n-reid.onnx"
	FINETUNED = "../../models/osnet_finetuned.pth.tar"
	# Use GPU if available, otherwise CPU
	DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

	parser = argparse.ArgumentParser(description="Process track: extract crops and compare pretrained vs finetuned ReID embeddings.")
	parser.add_argument("--plot-tsne", action='store_true', help="Esegue solo il plot TSNE sugli embeddings salvati nella cartella output")

	args = parser.parse_args()

	if args.plot_tsne:
		track_name = os.path.basename(os.path.normpath(TRACK_DIR))
		out_dir = os.path.join(OUTPUT, f"crop_and_embedding_{track_name}")
		pretrained_np = os.path.join(out_dir, "pretrained_embeddings.npy")
		finetuned_np = os.path.join(out_dir, "finetuned_embeddings.npy")
		meta = os.path.join(out_dir, "metadata.json")

		if not os.path.exists(pretrained_np) or not os.path.exists(finetuned_np) or not os.path.exists(meta):
			raise FileNotFoundError("Embeddings o metadata non trovati. Esegui prima l'estrazione (senza --plot-tsne).")

		plot_tsne(pretrained_np, meta, os.path.join(out_dir, "tsne_pretrained.png"), title="TSNE - pretrained ONNX")
		plot_tsne(finetuned_np, meta, os.path.join(out_dir, "tsne_finetuned.png"), title="TSNE - finetuned ReID")

		intra_rows = [
			("out13.mp4", ["out13.mp4"]),
			("out4.mp4", ["out4.mp4"]),
			("out2.mp4", ["out2.mp4"]),
		]
		cross_rows = [
			("out13.mp4", ["out2.mp4", "out4.mp4"]),
			("out2.mp4", ["out13.mp4", "out4.mp4"]),
			("out4.mp4", ["out13.mp4", "out2.mp4"]),
		]

		for query_video, candidate_videos in intra_rows:
			create_rank_list_plot(pretrained_np, meta, os.path.join(out_dir, f"ranklist_pretrained_intra_{os.path.splitext(query_video)[0]}.png"), title=f"Pretrained ONNX - Intra-Video Rank List ({query_video})", query_video=query_video, candidate_videos=candidate_videos, top_k=5)
			create_rank_list_plot(finetuned_np, meta, os.path.join(out_dir, f"ranklist_finetuned_intra_{os.path.splitext(query_video)[0]}.png"), title=f"Finetuned Re-ID - Intra-Video Rank List ({query_video})", query_video=query_video, candidate_videos=candidate_videos, top_k=5)

		for query_video, candidate_videos in cross_rows:
			create_rank_list_plot(pretrained_np, meta, os.path.join(out_dir, f"ranklist_pretrained_cross_{os.path.splitext(query_video)[0]}.png"), title=f"Pretrained ONNX - Cross-Video Rank List ({query_video})", query_video=query_video, candidate_videos=candidate_videos, top_k=5)
			create_rank_list_plot(finetuned_np, meta, os.path.join(out_dir, f"ranklist_finetuned_cross_{os.path.splitext(query_video)[0]}.png"), title=f"Finetuned Re-ID - Cross-Video Rank List ({query_video})", query_video=query_video, candidate_videos=candidate_videos, top_k=5)
		return

	# Run full processing using hardcoded paths and device; process all frames
	process_track(TRACK_DIR, OUTPUT, PRETRAINED, FINETUNED, device=DEVICE, max_frames=None)


if __name__ == '__main__':
	main()