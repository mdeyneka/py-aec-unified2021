import argparse
import numpy as np
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(
        description="Perform Acoustic Echo Cancellation, Dereverberation and Blind Source Separation." \
        "Depends on mode selected it will perform AEC, DR and BSS in different orders.",
    )
    parser.add_argument(
        "--microphone",
        type=Path,
        action="append",
        required=True,
        help="Microphone recording (can be specified multiple times)." \
        "The input audio files should be in WAV format and have the same sample rate."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        action="append",
        required=True,
        help="Reference signal (can be specified multiple times)." \
        "The input audio files should be in WAV format and have the same sample rate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.cwd(),
        help="Output results directory (default: current directory)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["aec_dr_bss", "dr_aec_bss", "draec_bss"],
        default="aec_dr_bss",
        help=(
            "Audio processing mode: "
            "'aec_dr_bss' (AEC -> DR -> BSS), "
            "'dr_aec_bss' (DR -> AEC -> BSS), "
            "'draec_bss' (joint DR-AEC -> BSS). "
            "Default: aec_dr_bss."
        ),
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    num_mics = len(args.microphone)
    num_refs = len(args.reference)
    import soundfile as sf
    for mic_file in args.microphone:
        if not mic_file.is_file():
            raise FileNotFoundError(f"Microphone file not found: {mic_file}")
    for ref_file in args.reference:
        if not ref_file.is_file():
            raise FileNotFoundError(f"Reference file not found: {ref_file}")
    audio_data: np.ndarray | None = None
    sample_rate: int | None = None
    audio_files = [*args.microphone, *args.reference]
    for i, audio_file in enumerate([*args.microphone, *args.reference]):
        data, sr = sf.read(audio_file)
        if sample_rate is None:
            sample_rate = sr
        elif sample_rate != sr:
            raise ValueError(f"Sample rate mismatch: {audio_file} has {sr}, expected {sample_rate}")
        if audio_data is None:
            audio_data = np.empty((len(data), len([*args.microphone, *args.reference])), dtype=data.dtype)
        audio_data[:, i] = data

    audio_data = [audio_data[:, i] for i in range(num_mics + num_refs)]
    data_length = len(audio_data[0])
    if args.mode == "aec_dr_bss":
        from aec_dr_bss import aec_dr_bss
        output = aec_dr_bss(num_mics, num_refs, audio_data)
    elif args.mode == "dr_aec_bss":
        from dr_aec_bss import dr_aec_bss
        output = dr_aec_bss(num_mics, num_refs, audio_data)
    elif args.mode == "draec_bss":
        from draec_bss import draec_bss
        output = draec_bss(num_mics, num_refs, audio_data)

    for i in range(num_mics):
        output[i] = output[i][:data_length]
    sf.write(args.output/Path("output_0.wav"), output[0], sample_rate)
    sf.write(args.output/Path("output_1.wav"), output[1], sample_rate)