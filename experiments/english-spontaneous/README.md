# Offline conversational English research candidate

This bundle reproduces the separately evaluated candidate without installing it in Sam's voice chat. It uses the existing Sam feature and pronunciation modules and their shipped local model assets. Inference requires NumPy and PyTorch. The acoustic model is loaded from a numeric NumPy archive and the tokenizer reads a plain JSON merge table.

Run the experiment with the Python environment used by Sam, replacing both paths with the local project checkout and a mono PCM16 WAV recording of at most 18 seconds.

```sh
/path/to/Sam/.venv/bin/python recognize.py --project /path/to/Sam --wav /path/to/recording.wav
```

For acoustic analysis, `--features file.npy` accepts the existing 70-column observations at 50 frames per second. The output gives the proposed transcript, confidence, whether the frozen rule accepted it, and whether confirmation is needed. The installed tutor's bilingual routing and Chrome microphone UI are outside this research command.

The 1,604,726-parameter local network combines the project's own English spelling encoder with four new 144-dimensional convolutional self-attention layers. A character head, a 192-unit byte-pair spelling head, a phoneme head and a text decoder conditioned on the recording train jointly. The release checkpoint came from step 4,600 of the final training stage. The acoustic file contains its exact tensors and observation normalization. The experimental word-segment model and word language model are included. `metadata.json` lists checksums and the required pre-existing Sam weights.

The frozen internal comparison covered 236 spontaneous recordings. The previous acoustic route made 1,577 word edits across 1,983 reference words. The candidate made 1,186. It accepted two short, verbatim replies. The candidate did not demonstrate two additional substantive full answers on recordings with a prior documented request for confirmation. The production tutor continues to use its previously evaluated route.

## Training sources and credits

AMI Meeting Corpus by the AMI Consortium, under Creative Commons Attribution 4.0. The original IHM training recordings were trimmed or converted to local acoustic observations. The 14,881 additional AMI recordings came from 58 previously unused speakers across 19 new meeting families. https://groups.inf.ed.ac.uk/ami/corpus/ and https://huggingface.co/datasets/edinburghcstr/ami

ASCEND by Holy Lovenia, Samuel Cahyawijaya, Genta Indra Winata, Peng Xu, Xu Yan, Zihan Liu, Rita Frieske, Tiezheng Yu, Wenliang Dai, Elham J. Barezi and colleagues, LREC 2022, under Creative Commons Attribution-ShareAlike 4.0. Only the permitted training speakers in the official training partition contributed acoustic training targets. https://huggingface.co/datasets/CAiRE/ASCEND

The general read training recordings and phonetic dictionary retain the source credits in the Sam project's `notices/english-spelling.txt`, `notices/english-connected-speech.txt`, `notices/english-answer-phones.txt` and CMUdict license. The newly derived acoustic model, tokenizer and confidence parameters are distributed under CC BY-SA 4.0 with these source credits. https://creativecommons.org/licenses/by-sa/4.0/
