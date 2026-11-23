The original CMU ARCTIC SLT and BDL 0.95 recordings and phonetic labels are
from Carnegie Mellon University, Language Technologies Institute.
Source: http://festvox.org/cmu_arctic/
License notices are included unchanged in this directory.

Modifications in this project: a custom training pipeline transformed the
annotated recordings into a small phoneme classifier. A separate custom
unit-selection pipeline trimmed, selected and joined parts of the SLT and
BDL recordings to build two separate lesson voices. The studio's voice-demo.wav contains the
same synthesized lesson sentence twice. The second reading applies broad
pitch, duration and spectral adjustments estimated from six parallel SLT
and BDL corpus recordings. Rebuild it with python3 scripts/voice_demo.py.
The original Festival voice and CMU speech
recognition model are not included.

The offline English pronunciation dictionary in data/cmudict.dict.gz is the
unmodified cmudict.dict text from the CMUdict project, compressed with gzip.
Source: https://github.com/cmusphinx/cmudict
SHA256 of the uncompressed source: 81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22
The original license is reproduced in CMUdict-LICENSE.txt. The program maps
ARPAbet stress markers to the local acoustic model's phone inventory.

The free conversation glossary is derived from WordNet 3.1, copyright 2011
by Princeton University. Its license is included in WordNet-3.1-LICENSE.txt.
Source: https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz
Rebuild with: python3 scripts/build_english_glossary.py wn3.1.dict.tar.gz
The compact glossary selects one attested sense per lemma when available and
otherwise uses sense order. It omits example quotations and long glosses.

The offline lexical graph (data/lexical_graph.json.gz) is also derived from
Princeton WordNet 3.1 under WordNet-3.1-LICENSE.txt. It contains lemma sense
rankings, morphology and selected typed sense/word relations. The tutor
traverses those relations locally to derive propositions. Rebuild with:
python3 scripts/build_lexical_graph.py wn3.1.dict.tar.gz

The reverse dictionary (data/word_clues.npz) indexes the noun senses and
descriptions in lexical_graph.json.gz from the same WordNet 3.1 release.
No question-and-answer pairs are used to build this index. Rebuild with:
python3 scripts/build_word_clues.py
