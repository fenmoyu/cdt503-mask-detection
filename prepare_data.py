"""Prepare a shared original-image split for the CNN and YOLO experiments."""

import argparse
import csv
import hashlib
import io
import json
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image, ImageDraw


PROJECT = Path(__file__).resolve().parent
CLASSES = ("with_mask", "without_mask", "mask_weared_incorrect")
SPLITS = ("train", "val", "test")
SEED = 503


@dataclass(frozen=True)
class Face:
    class_id: int
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class Sample:
    member: str
    size: tuple[int, int]
    faces: tuple[Face, ...]
    pixel_hash: bytes
    difference_hash: int
    thumbnail: bytes


def read_samples(source):
    members = source.namelist()
    images = {PurePosixPath(name).stem: name for name in members if name.startswith("images/") and name.endswith(".png")}
    annotations = {PurePosixPath(name).stem: name for name in members if name.startswith("annotations/") and name.endswith(".xml")}
    if not images or images.keys() != annotations.keys():
        raise ValueError("Every original image must have a matching XML annotation")

    samples, clipped = {}, []
    for stem, member in sorted(images.items()):
        root = ElementTree.fromstring(source.read(annotations[stem]))
        with Image.open(io.BytesIO(source.read(member))) as original:
            image = original.convert("RGB")
        width, height = image.size
        declared_size = (int(root.findtext("size/width")), int(root.findtext("size/height")))
        if image.size != declared_size or root.findtext("filename") != PurePosixPath(member).name:
            raise ValueError(f"Image and XML metadata disagree for {stem}")

        faces = []
        for index, obj in enumerate(root.findall("object")):
            class_id = CLASSES.index(obj.findtext("name"))
            xmin, ymin, xmax, ymax = (
                int(obj.findtext(f"bndbox/{side}")) for side in ("xmin", "ymin", "xmax", "ymax")
            )
            # Convert the 1-based VOC box to 0-based, half-open pixel edges.
            untrimmed = (xmin - 1, ymin - 1, xmax, ymax)
            box = (max(0, xmin - 1), max(0, ymin - 1), min(width, xmax), min(height, ymax))
            left, top, right, bottom = box
            if left >= right or top >= bottom:
                raise ValueError(f"Invalid face rectangle for {stem}, object {index}: {untrimmed}")
            if box != untrimmed:
                clipped.append({"image": stem, "object": index, "before": untrimmed, "after": box})
            faces.append(Face(class_id, box))
        if not faces:
            raise ValueError(f"No face annotations for {stem}")

        small_gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
        difference_hash = 0
        for row in range(8):
            for column in range(8):
                index = row * 9 + column
                if small_gray[index] < small_gray[index + 1]:
                    difference_hash |= 1 << (row * 8 + column)
        samples[stem] = Sample(
            member,
            image.size,
            tuple(faces),
            hashlib.sha256(image.tobytes()).digest(),
            difference_hash,
            image.resize((16, 16), Image.Resampling.BILINEAR).tobytes(),
        )
    return samples, clipped


def find_duplicate_pairs(samples):
    pairs = []
    originals = list(samples.items())
    for index, (stem, image) in enumerate(originals):
        for other_stem, other in originals[:index]:
            if image.size == other.size and image.pixel_hash == other.pixel_hash:
                pairs.append({"images": [other_stem, stem], "kind": "identical_pixels"})
                continue
            if (image.difference_hash ^ other.difference_hash).bit_count() > 4:
                continue
            aspect_ratio = (image.size[0] * other.size[1]) / (image.size[1] * other.size[0])
            if abs(aspect_ratio - 1) > 0.03:
                continue
            mean_difference = sum(abs(a - b) for a, b in zip(image.thumbnail, other.thumbnail)) / len(image.thumbnail)
            if mean_difference <= 6:
                pairs.append({"images": [other_stem, stem], "kind": "similar_thumbnail"})
    return pairs


def allocate(items_by_signature, seats):
    total = sum(len(items) for items in items_by_signature.values())
    if not 0 <= seats <= total or not total:
        raise ValueError("Not enough eligible originals to make the requested split")
    quotas = {signature: divmod(len(items) * seats, total) for signature, items in items_by_signature.items()}
    remaining = seats - sum(count for count, remainder in quotas.values())
    extras = set(sorted(quotas, key=lambda signature: (-quotas[signature][1], signature))[:remaining])
    return {signature: count + (signature in extras) for signature, (count, _) in quotas.items()}


def split_originals(samples, duplicates):
    # Keep all copies available for training, and give each evaluation image its own source.
    training_only = {stem for pair in duplicates for stem in pair["images"]}
    assignments = {stem: "train" for stem in sorted(training_only)}
    buckets = defaultdict(list)
    for stem, sample in samples.items():
        if stem not in training_only:
            signature = tuple(sorted({face.class_id for face in sample.faces}))
            buckets[signature].append(stem)

    rng = random.Random(SEED)
    for items in buckets.values():
        rng.shuffle(items)
    evaluation_size = round(len(samples) * 0.1)
    for split in ("val", "test"):
        for signature, count in allocate(buckets, evaluation_size).items():
            originals = buckets[signature]
            assignments.update((stem, split) for stem in originals[:count])
            buckets[signature] = originals[count:]
    for originals in buckets.values():
        assignments.update((stem, "train") for stem in originals)
    return assignments


def box_counts(samples, assignments):
    counts = {split: Counter() for split in SPLITS}
    for stem, sample in samples.items():
        counts[assignments[stem]].update(CLASSES[face.class_id] for face in sample.faces)
    for split, counter in counts.items():
        if set(counter) != set(CLASSES):
            raise ValueError(f"Split {split} is missing a class")
    return {split: {name: counts[split][name] for name in CLASSES} for split in SPLITS}


def yolo_row(face, size):
    width, height = size
    left, top, right, bottom = face.box
    values = ((left + right) / (2 * width), (top + bottom) / (2 * height), (right - left) / width, (bottom - top) / height)
    return f"{face.class_id} " + " ".join(f"{value:.10f}" for value in values)


def write_data(staging, destination, source, samples, assignments):
    for split in SPLITS:
        for kind in ("images", "labels"):
            (staging / "yolo" / kind / split).mkdir(parents=True)
        for class_id, name in enumerate(CLASSES):
            (staging / "cnn" / split / f"{class_id}_{name}").mkdir(parents=True)

    with (staging / "split_manifest.csv").open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(["original_image", "split", *CLASSES])
        for stem, sample in samples.items():
            split = assignments[stem]
            original = source.read(sample.member)
            (staging / "yolo" / "images" / split / f"{stem}.png").write_bytes(original)
            rows = [yolo_row(face, sample.size) for face in sample.faces]
            (staging / "yolo" / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + "\n", encoding="ascii")
            with Image.open(io.BytesIO(original)) as image:
                rgb = image.convert("RGB")
            for index, face in enumerate(sample.faces):
                crop_dir = staging / "cnn" / split / f"{face.class_id}_{CLASSES[face.class_id]}"
                rgb.crop(face.box).save(crop_dir / f"{stem}_{index:03d}.png")
            class_count = Counter(face.class_id for face in sample.faces)
            writer.writerow([f"{stem}.png", split, *(class_count[class_id] for class_id in range(len(CLASSES)))])

    dataset_root = json.dumps((destination / "yolo").as_posix())
    class_names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    (staging / "yolo" / "data.yaml").write_text(
        f"path: {dataset_root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{class_names}\n",
        encoding="utf-8",
    )


def draw_label_preview(staging, samples, assignments, clipped):
    colors = ("#28e5b5", "#ff7575", "#ffd35a")
    clipped_stems = {entry["image"] for entry in clipped}
    tile_width, tile_height = 360, 245
    sheet = Image.new("RGB", (tile_width * 3, tile_height * 3 + 38), "#151b23")
    draw = ImageDraw.Draw(sheet)
    for class_id, name in enumerate(CLASSES):
        draw.text((12 + tile_width * class_id, 12), f"{class_id}  {name}", fill=colors[class_id])
    used = set()
    for row, split in enumerate(SPLITS):
        for column, class_id in enumerate(range(len(CLASSES))):
            candidates = [stem for stem, sample in samples.items() if assignments[stem] == split and stem not in used
                          and any(face.class_id == class_id for face in sample.faces)]
            stem = min(candidates, key=lambda name: (name not in clipped_stems, len(samples[name].faces), name))
            used.add(stem)
            image_path = staging / "yolo" / "images" / split / f"{stem}.png"
            with Image.open(image_path) as original:
                image = original.convert("RGB")
            image.thumbnail((tile_width - 16, tile_height - 32))
            offset_x = column * tile_width + 8
            offset_y = row * tile_height + 60
            sheet.paste(image, (offset_x, offset_y))
            draw.text((offset_x, offset_y - 15), f"{split}   {stem}.png", fill="white")
            label_path = staging / "yolo" / "labels" / split / f"{stem}.txt"
            for label in label_path.read_text(encoding="ascii").splitlines():
                cls, cx, cy, w, h = map(float, label.split())
                left = offset_x + (cx - w / 2) * (image.width - 1)
                top = offset_y + (cy - h / 2) * (image.height - 1)
                right = offset_x + (cx + w / 2) * (image.width - 1)
                bottom = offset_y + (cy + h / 2) * (image.height - 1)
                color = colors[int(cls)]
                draw.rectangle((left, top, right, bottom), outline=color, width=2)
                draw.text((left + 2, max(offset_y, top - 12)), str(int(cls)), fill=color, stroke_width=1, stroke_fill="black")
    sheet.save(staging / "label_preview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT / "data" / "source" / "face-mask-detection.zip")
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "prepared")
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"{destination} already exists. Select an unused --output path to prepare another copy.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with args.archive.open("rb") as archive_file:
        archive_sha256 = hashlib.file_digest(archive_file, "sha256").hexdigest()
    with ZipFile(args.archive) as source, tempfile.TemporaryDirectory(dir=destination.parent, prefix=".prepare-") as temporary:
        samples, clipped = read_samples(source)
        duplicates = find_duplicate_pairs(samples)
        assignments = split_originals(samples, duplicates)
        face_counts = box_counts(samples, assignments)
        image_counts = Counter(assignments.values())
        summary = {
            "source": "https://www.kaggle.com/datasets/andrewmvd/face-mask-detection",
            "archive_sha256": archive_sha256,
            "split_seed": SEED,
            "class_order": CLASSES,
            "image_counts": {split: image_counts[split] for split in SPLITS},
            "box_counts": face_counts,
            "clipped_boxes": clipped,
            "training_only_duplicate_pairs": duplicates,
        }
        staging = Path(temporary) / "prepared"
        write_data(staging, destination, source, samples, assignments)
        draw_label_preview(staging, samples, assignments, clipped)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)

    for split in SPLITS:
        print(f"{split}: {image_counts[split]} images, {face_counts[split]}")
    print(f"Clipped {len(clipped)} boxes; kept {len(duplicates)} duplicate pairs in training")
    print(destination)


if __name__ == "__main__":
    main()
