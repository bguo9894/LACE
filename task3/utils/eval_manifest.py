from pathlib import Path


def load_frame_manifest(path, dataset_length):
    path = Path(path)
    indices = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            index = int(line)
        except ValueError as error:
            raise ValueError(
                f"{path}:{line_number}: expected one integer frame index, got {line!r}"
            ) from error
        indices.append(index)

    if not indices:
        raise ValueError(f"Frame manifest is empty: {path}")
    if len(indices) != len(set(indices)):
        raise ValueError(f"Frame manifest contains duplicate indices: {path}")

    invalid = [index for index in indices if index < 0 or index >= dataset_length]
    if invalid:
        raise ValueError(
            f"Frame manifest indices are outside dataset range [0, {dataset_length}): "
            f"{invalid[:10]}"
        )
    return indices
