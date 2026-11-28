# About
This clone was created to improve following:
- Creating a Python environment using uv utility
- Added the ability to use a command-line utility to process any audio data in WAV format
- Structuring code for easier understanding
- More documentation

# Python environment setup

## Prerequisites
uv utility should be installed. You can do this by following the [official instructions](https://docs.astral.sh/uv/getting-started/installation/)

## Create the environment and install dependencies
In the root directory, run
```bash
uv sync --locked
```

## Activate the environment
Depending on your operating system:

### macOS / Linux
```bash
source .venv/bin/activate
```

### Windows
```bash
.venv\Scripts\Activate.ps1
```

## Execution
Following command will create two files: output_0.wav and output_1.wav in the root directory
```bash
python ./audio-enhancer.py --microphone ./data/mic_1.wav --microphone ./data/mic_2.wav --reference ./data/speaker_ref.wav --mode aec_dr_bss
```

For more information about utility run:
```bash
python ./audio-enhancer.py --help
```

# py-aec-unified2021

A python AEC unified2021 implemention [Joint Online Multichannel Acoustic Echo Cancellation, Speech Dereverberation and Source Separation
](https://arxiv.org/abs/2104.04325)

If you have any questions or advices, please issue or mail shmzhang@npu-aslp.org
