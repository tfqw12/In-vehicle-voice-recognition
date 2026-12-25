# Third-party sources and attribution

The Apache-2.0 license at the project root covers original project code. Upstream models, source packages and datasets retain their respective terms.

| Component | Pinned source | Publication approach |
|---|---|---|
| Qwen3-ASR-0.6B-hf | Qwen/Qwen3-ASR-0.6B-hf revision 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c | Download separately and verify recorded hashes |
| Qwen3-ASR reference implementation | QwenLM/Qwen3-ASR commit 7c6daf77a2421100f5fb066495372c00129d39ff | Cite upstream project |
| WeSep | wenet-e2e/wesep commit 4c899c49c300a83f9cfd0d06a4acde7894abae0c, wesep_2024 branch | Fetch separately, preserve upstream terms |
| WeSpeaker | wenet-e2e/wespeaker commit 58071902625ae6b072befda2932a38e9b38d5f26 | Fetch separately, preserve upstream Apache-2.0 license |
| WeSep BSRNN + ECAPA checkpoint | wenet/wesep_pretrained_models, bsrnn_ecapa_vox1.tar.gz | Download separately, verify avg_model.pt SHA-256 in provenance.json, retain provider terms |
| Silero VAD | silero-vad 5.1.2 | Install separately, preserve package license |
| AISHELL-5 Dev | OpenSLR resource 159 | Obtain from the provider, retain CC BY-SA 4.0 attribution and terms |

The dataset catalog is https://www.openslr.org/159/ . The catalog identifies CC BY-SA 4.0. A previous project discussion used a different license label. This release follows the catalog for the archive used here.

The public release contains code, configuration and text-free metric tables. Recordings, natural conversation references, recognition texts, embeddings, weights and third-party source trees remain outside the release snapshot.

WeSep citation follows the Interspeech 2024 paper, DOI 10.21437/Interspeech.2024-1840. Cite AISHELL-5 and Qwen3-ASR using the references supplied by their respective providers. The software citation file describes this benchmark release.
