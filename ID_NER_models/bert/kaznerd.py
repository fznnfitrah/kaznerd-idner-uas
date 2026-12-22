# coding=utf-8
"""ID_NER dataset loader (KazNERD-format IOB2)"""

import datasets

logger = datasets.logging.get_logger(__name__)

_DESCRIPTION = "ID_NER dataset in KazNERD IOB2 format"
_URL = "../data/"
_TRAINING_FILE = "IOB2_train.txt"
_DEV_FILE = "IOB2_valid.txt"
_TEST_FILE = "IOB2_test.txt"

# 25 labels from ID_NER/labels.txt (O + 12 entity types x B/I)
LABEL_NAMES = [
    "O",
    "B-ADVO", "I-ADVO",
    "B-ARTV", "I-ARTV",
    "B-CRIA", "I-CRIA",
    "B-DEFN", "I-DEFN",
    "B-JUDG", "I-JUDG",
    "B-JUDP", "I-JUDP",
    "B-PENA", "I-PENA",
    "B-PROS", "I-PROS",
    "B-PUNI", "I-PUNI",
    "B-REGI", "I-REGI",
    "B-TIMV", "I-TIMV",
    "B-VERN", "I-VERN",
]


class KazNERDConfig(datasets.BuilderConfig):
    """BuilderConfig for ID_NER/KazNERD-format dataset."""

    def __init__(self, **kwargs):
        super(KazNERDConfig, self).__init__(**kwargs)


class KazNERD(datasets.GeneratorBasedBuilder):
    """KazNERD-format dataset builder."""

    BUILDER_CONFIGS = [
        KazNERDConfig(name="kaznerd", version=datasets.Version("1.0.0"), description="ID_NER dataset"),
    ]

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            supervised_keys=None,
            features=datasets.Features(
                {
                    "id": datasets.Value("string"),
                    "tokens": datasets.Sequence(datasets.Value("string")),
                    "ner_tags": datasets.Sequence(
                        datasets.features.ClassLabel(names=LABEL_NAMES)
                    ),
                }
            ),
        )

    def _split_generators(self, dl_manager):
        urls_to_download = {
            "train": f"{_URL}{_TRAINING_FILE}",
            "dev": f"{_URL}{_DEV_FILE}",
            "test": f"{_URL}{_TEST_FILE}",
        }
        downloaded_files = dl_manager.download_and_extract(urls_to_download)
        return [
            datasets.SplitGenerator(name=datasets.Split.TRAIN, gen_kwargs={"filepath": downloaded_files["train"]}),
            datasets.SplitGenerator(name=datasets.Split.VALIDATION, gen_kwargs={"filepath": downloaded_files["dev"]}),
            datasets.SplitGenerator(name=datasets.Split.TEST, gen_kwargs={"filepath": downloaded_files["test"]}),
        ]

    def _generate_examples(self, filepath):
        logger.info("⏳ Generating examples from = %s", filepath)
        with open(filepath, encoding="utf-8") as f:
            guid = 0
            tokens = []
            ner_tags = []
            for line in f:
                line = line.rstrip("\n").rstrip("\r")
                if line == "":
                    if tokens:
                        yield guid, {
                            "id": str(guid),
                            "tokens": tokens,
                            "ner_tags": ner_tags,
                        }
                        guid += 1
                        tokens = []
                        ner_tags = []
                else:
                    splits = line.split()
                    if len(splits) < 2:
                        continue
                    tokens.append(splits[0])
                    ner_tags.append(splits[-1].strip())
            # Emit last sentence if file doesn't end with a blank line.
            if tokens:
                yield guid, {
                    "id": str(guid),
                    "tokens": tokens,
                    "ner_tags": ner_tags,
                }
