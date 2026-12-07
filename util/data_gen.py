import os
import codecs
import hashlib
import json
import re
import numpy as np
from tqdm import tqdm
from collections import Counter
from nltk.tokenize import word_tokenize
from util.data_util import load_json, load_lines, load_pickle, save_pickle, time_to_index
import pickle
# from transformers import DistilBertTokenizer
PAD, UNK = "<PAD>", "<UNK>"


TEXT_AUG_VERSION = "strict_syntax_aug_v1"


def _tokenize_sentence(sentence):
    return word_tokenize(sentence.strip().lower(), language="english")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_without_duplicate_keys(path):
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(
                    "Duplicate JSON key {!r} found in {}".format(key, path)
                )
            result[key] = value
        return result

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=reject_duplicate_keys)


def attach_text_augmentations(train_data, data_dir, task, max_pos_len, emb_vocab):
    """
    Attach reviewed augmentation candidates to training records by QID.

    The original query remains the first candidate. Invalid individual
    candidates are rejected without dropping the original training sample.
    """
    augmentation_files = {
        "charades": "charades_sta_train_aug.json",
        "activitynet": "train_aug.json",
    }
    if task not in augmentation_files:
        raise ValueError(
            "Text augmentation supports only task='charades' or "
            "task='activitynet'; received {!r}".format(task)
        )

    augmentation_path = os.path.join(data_dir, augmentation_files[task])
    if not os.path.isfile(augmentation_path):
        raise FileNotFoundError(
            "Text augmentation is enabled, but the file does not exist: {}".format(
                augmentation_path
            )
        )

    augmentation_data = _load_json_without_duplicate_keys(augmentation_path)
    if not isinstance(augmentation_data, dict):
        raise ValueError("The augmentation JSON root must be an object keyed by QID.")

    qids = [str(record["qid"]) for record in train_data]
    if len(qids) != len(set(qids)):
        raise ValueError("Duplicate QIDs were found in the original training split.")

    source_qids = set(qids)
    augmentation_qids = set(str(qid) for qid in augmentation_data.keys())
    missing_qids = source_qids - augmentation_qids
    unknown_qids = augmentation_qids - source_qids
    if missing_qids or unknown_qids:
        raise ValueError(
            "Augmentation QID mismatch: missing={}, unknown={}".format(
                len(missing_qids), len(unknown_qids)
            )
        )

    accepted_two = 0
    accepted_one = 0
    accepted_zero = 0
    rejected_candidates = 0
    rejection_reasons = {
        "empty": 0,
        "duplicate_or_original": 0,
        "punctuation_only": 0,
        "too_long": 0,
        "new_oov": 0,
    }

    for record in train_data:
        qid = str(record["qid"])
        item = augmentation_data[qid]
        if not isinstance(item, dict):
            raise ValueError("Augmentation entry for {} must be an object.".format(qid))
        if "original" not in item or "augmented" not in item:
            raise ValueError(
                "Augmentation entry for {} must contain 'original' and 'augmented'.".format(
                    qid
                )
            )
        if not isinstance(item["original"], str):
            raise ValueError("The original field for {} must be a string.".format(qid))
        if _tokenize_sentence(item["original"]) != record["words"]:
            raise ValueError(
                "Original text does not match the source query for QID {}.".format(qid)
            )

        candidates = item["augmented"]
        if not isinstance(candidates, list) or len(candidates) > 2:
            raise ValueError(
                "The augmented field for {} must be a list with at most two items.".format(
                    qid
                )
            )

        accepted_words = []
        seen_candidates = set()
        for candidate in candidates:
            if not isinstance(candidate, str):
                raise ValueError(
                    "Every augmented candidate for {} must be a string.".format(qid)
                )

            candidate_words = _tokenize_sentence(candidate)
            candidate_key = tuple(candidate_words)
            if not candidate_words:
                rejection_reasons["empty"] += 1
                rejected_candidates += 1
                continue
            if candidate_words == record["words"] or candidate_key in seen_candidates:
                rejection_reasons["duplicate_or_original"] += 1
                rejected_candidates += 1
                continue
            original_without_punctuation = [
                token for token in record["words"]
                if re.search(r"[A-Za-z0-9]", token)
            ]
            candidate_without_punctuation = [
                token for token in candidate_words
                if re.search(r"[A-Za-z0-9]", token)
            ]
            if candidate_without_punctuation == original_without_punctuation:
                rejection_reasons["punctuation_only"] += 1
                rejected_candidates += 1
                continue
            if len(candidate_words) > max_pos_len:
                rejection_reasons["too_long"] += 1
                rejected_candidates += 1
                continue

            # Any newly introduced alphabetic token must have a real GloVe
            # entry. Existing OOV tokens in the original sentence retain IMG's
            # original UNK behavior.
            added_tokens = Counter(candidate_words) - Counter(record["words"])
            new_oov = [
                token for token in added_tokens
                if re.search(r"[A-Za-z]", token) and token not in emb_vocab
            ]
            if new_oov:
                rejection_reasons["new_oov"] += 1
                rejected_candidates += 1
                continue

            accepted_words.append(candidate_words)
            seen_candidates.add(candidate_key)

        record["augmented_words"] = accepted_words
        if len(accepted_words) == 2:
            accepted_two += 1
        elif len(accepted_words) == 1:
            accepted_one += 1
        else:
            accepted_zero += 1

    metadata = {
        "path": augmentation_path,
        "sha256": _sha256_file(augmentation_path),
        "version": TEXT_AUG_VERSION,
        "samples_two": accepted_two,
        "samples_one": accepted_one,
        "samples_zero": accepted_zero,
        "rejected_candidates": rejected_candidates,
        "rejection_reasons": rejection_reasons,
    }
    print(
        "[TEXT AUG] two={}, one={}, zero={}, rejected_candidates={}".format(
            accepted_two, accepted_one, accepted_zero, rejected_candidates
        ),
        flush=True,
    )
    print("[TEXT AUG] rejection reasons: {}".format(rejection_reasons), flush=True)
    return metadata

# def bert_embedding(sentence, tokenizer):
#     query_token = tokenizer(sentence, return_tensors="pt", padding=True)
#     word_lens = query_token['attention_mask'].sum(dim=1)
#     queries = query_token['input_ids']
#     return queries, word_lens

class CharadesProcessor:
    def __init__(self):
        super(CharadesProcessor, self).__init__()
        self.idx_counter = 0

    def reset_idx_counter(self):
        self.idx_counter = 0

    def process_data(self, data, charades, scope):
        results = []
        for line in tqdm(data, total=len(data), desc='process charades-sta {}'.format(scope)):
            line = line.lstrip().rstrip()
            if len(line) == 0:
                continue
            video_info,qid, sentence = line.split('##')
            vid, start_time, end_time = video_info.split(' ')
            duration = float(charades[vid]['duration'])
            start_time = max(0.0, float(start_time))
            end_time = min(float(end_time), duration)
            words = word_tokenize(sentence.strip().lower(), language="english")
            record = {'sample_id': self.idx_counter, 'vid': str(vid),'qid':qid, 's_time': start_time, 'e_time': end_time,
                      'duration': duration, 'words': words}
            results.append(record)
            self.idx_counter += 1
        return results

    def convert(self, data_dir):
        self.reset_idx_counter()
        if not os.path.exists(data_dir):
            raise ValueError('data dir {} does not exist'.format(data_dir))
        # load raw data
        charades = load_json(os.path.join(data_dir, 'charades.json'))
        
        train_data = load_lines(os.path.join(data_dir, 'charades_sta_train_qid.txt'))

        test_data = load_lines(os.path.join(data_dir, 'charades_sta_test_qid.txt'))
        
        train_set = self.process_data(train_data, charades, scope='train')
        test_set = self.process_data(test_data, charades, scope='test')
        
        return train_set, None, test_set

class CharadesAMProcessor:
    def __init__(self):
        super(CharadesAMProcessor, self).__init__()
        self.idx_counter = 0

    def reset_idx_counter(self):
        self.idx_counter = 0

    def process_data(self, data, charades, scope):
        results = []
        for line in tqdm(data, total=len(data), desc='process charades-sta {}'.format(scope)):
            line = line.lstrip().rstrip()
            if len(line) == 0:
                continue
            video_info,qid, sentence = line.split('##')
            vid, start_time, end_time = video_info.split(' ')
            duration = float(charades[vid]['duration'])
            start_time = max(0.0, float(start_time))
            end_time = min(float(end_time), duration)
            words = word_tokenize(sentence.strip().lower(), language="english")
            
            record = {'sample_id': self.idx_counter, 'vid': str(vid),'qid':qid, 's_time': start_time, 'e_time': end_time,
                      'duration': duration, 'words': words}
            results.append(record)
            self.idx_counter += 1
        return results

    def convert(self, data_dir):
        self.reset_idx_counter()
        if not os.path.exists(data_dir):
            raise ValueError('data dir {} does not exist'.format(data_dir))
        # load raw data
        charades = load_json(os.path.join(data_dir, 'charades.json'))
        
        train_data = load_lines(os.path.join(data_dir, 'charades_sta_train_qid.txt'))

        test_data = load_lines(os.path.join(data_dir, 'charades_audiomatter_qid.txt'))
        
        train_set = self.process_data(train_data, charades, scope='train')
        test_set = self.process_data(test_data, charades, scope='test')
        
        return train_set, None, test_set

class ActivityNetProcessor:
    def __init__(self):
        super(ActivityNetProcessor, self).__init__()
        self.idx_counter = 0

    def reset_idx_counter(self):
        self.idx_counter = 0

    def process_data(self, data, scope):
        results = []
        for vid, data_item in tqdm(data.items(), total=len(data), desc='process activitynet {}'.format(scope)):
            duration = float(data_item['duration'])
            if not (
                len(data_item["timestamps"])
                == len(data_item["sentences"])
                == len(data_item["qid"])
            ):
                raise ValueError(
                    "ActivityNet timestamps/sentences/qid length mismatch for video {}".format(
                        vid
                    )
                )
            for timestamp, sentence,qid in zip(data_item["timestamps"], data_item["sentences"],data_item["qid"]):
                start_time = max(0.0, float(timestamp[0]))
                end_time = min(float(timestamp[1]), duration)
                words = word_tokenize(sentence.strip().lower(), language="english")
                record = {'sample_id': self.idx_counter, 'vid': str(vid),'qid': str(qid),'s_time': start_time, 'e_time': end_time,
                          'duration': duration, 'words': words}
                results.append(record)
                self.idx_counter += 1
        return results

    def convert(self, data_dir):
        self.reset_idx_counter()
        if not os.path.exists(data_dir):
            raise ValueError('data dir {} does not exist'.format(data_dir))
        # load raw data
        train_data = load_json(os.path.join(data_dir, 'train_qid.json'))
        val_data = load_json(os.path.join(data_dir, 'val_2_qid.json'))
        test_data = load_json(os.path.join(data_dir, 'val_1_qid.json'))
        # process data
        train_set = self.process_data(train_data, scope='train')
        val_set = self.process_data(val_data, scope='val')
        test_set = self.process_data(test_data, scope='test')
        return train_set, None, test_set


def load_glove(glove_path):
    vocab = list()
    with codecs.open(glove_path, mode="r", encoding="utf-8") as f:
        for line in tqdm(f, total=2196018, desc="load glove vocabulary"):
            line = line.lstrip().rstrip().split(" ")
            if len(line) == 2 or len(line) != 301:
                continue
            word = line[0]
            vocab.append(word)
    return set(vocab)


def filter_glove_embedding(word_dict, glove_path):
    vectors = np.zeros(shape=[len(word_dict), 300], dtype=np.float32)
    with codecs.open(glove_path, mode="r", encoding="utf-8") as f:
        for line in tqdm(f, total=2196018, desc="load glove embeddings"):
            line = line.lstrip().rstrip().split(" ")
            if len(line) == 2 or len(line) != 301:
                continue
            word = line[0]
            if word in word_dict:
                vector = [float(x) for x in line[1:]]
                word_index = word_dict[word]
                vectors[word_index] = np.asarray(vector)
    return np.asarray(vectors)


def vocab_emb_gen(datasets, emb_path, emb_vocab=None):
    # Generate word and character dictionaries from original and (when enabled)
    # augmented training texts. Validation/test records remain original-only.
    if emb_vocab is None:
        emb_vocab = load_glove(emb_path)
    word_counter, char_counter = Counter(), Counter()
    for data in datasets:
        for record in data:
            text_candidates = [record['words']]
            text_candidates.extend(record.get('augmented_words', []))
            for words in text_candidates:
                for word in words:
                    word_counter[word] += 1
                    for char in list(word):
                        char_counter[char] += 1
    word_vocab = list()
    for word, _ in word_counter.most_common():
        if word in emb_vocab:
            word_vocab.append(word)
    tmp_word_dict = dict([(word, index) for index, word in enumerate(word_vocab)])
    vectors = filter_glove_embedding(tmp_word_dict, emb_path)
    word_vocab = [PAD, UNK] + word_vocab
    word_dict = dict([(word, idx) for idx, word in enumerate(word_vocab)])
    # generate character dict
    char_vocab = [PAD, UNK] + [char for char, count in char_counter.most_common() if count >= 5]
    char_dict = dict([(char, idx) for idx, char in enumerate(char_vocab)])
    return word_dict, char_dict, vectors


def _encode_text_words(words, word_dict, char_dict, max_pos_len):
    word_ids, char_ids = [], []
    for word in words[:max_pos_len]:
        word_id = word_dict[word] if word in word_dict else word_dict[UNK]
        char_id = [
            char_dict[char] if char in char_dict else char_dict[UNK]
            for char in word
        ]
        word_ids.append(word_id)
        char_ids.append(char_id)
    return word_ids, char_ids


def dataset_gen(data, vfeat_lens, word_dict, char_dict, max_pos_len, scope):
    dataset = list()
    for record in tqdm(data, total=len(data), desc='process {} data'.format(scope)):
        vid = record['vid']
        if vid not in vfeat_lens:
            continue
        s_ind, e_ind, _ = time_to_index(
            record['s_time'], record['e_time'], vfeat_lens[vid], record['duration']
        )

        original_word_ids, original_char_ids = _encode_text_words(
            record['words'], word_dict, char_dict, max_pos_len
        )
        result = {
            'sample_id': record['sample_id'],
            'vid': record['vid'],
            'qid': record['qid'],
            's_time': record['s_time'],
            'e_time': record['e_time'],
            'duration': record['duration'],
            'words': record['words'],
            's_ind': int(s_ind),
            'e_ind': int(e_ind),
            'v_len': vfeat_lens[vid],
            'w_ids': original_word_ids,
            'c_ids': original_char_ids,
        }

        # Only the training split receives alternative text candidates. The
        # original remains candidate zero, including samples with no accepted
        # augmentation (one candidate total).
        if scope == 'train' and 'augmented_words' in record:
            candidate_words = [record['words']] + record['augmented_words']
            encoded_candidates = [
                _encode_text_words(words, word_dict, char_dict, max_pos_len)
                for words in candidate_words
            ]
            result['augmented_words'] = record['augmented_words']
            result['w_ids_candidates'] = [item[0] for item in encoded_candidates]
            result['c_ids_candidates'] = [item[1] for item in encoded_candidates]

        dataset.append(result)
    return dataset


def gen_or_load_dataset(configs,new_json,old_json):
    if not os.path.exists(configs.save_dir):
        os.makedirs(configs.save_dir)
    data_dir = os.path.join('data', 'dataset', configs.task)
    if configs.task == "charadesAM":
        data_dir = os.path.join('data', 'dataset', 'charades')

    text_aug_enabled = bool(getattr(configs, "text_aug", False))
    augmentation_metadata = None
    if text_aug_enabled:
        if configs.task not in ("charades", "activitynet"):
            raise ValueError(
                "--text_aug supports only --task charades or --task activitynet."
            )
        if configs.visual_features != "i3d":
            raise ValueError(
                "--text_aug currently supports the GloVe word/character input path "
                "(--visual_features i3d) only."
            )
        if configs.suffix is None:
            raise ValueError(
                "--text_aug requires a non-empty --suffix to isolate its PKL/checkpoints."
            )
        augmentation_filename = (
            "charades_sta_train_aug.json"
            if configs.task == "charades"
            else "train_aug.json"
        )
        augmentation_path = os.path.join(data_dir, augmentation_filename)
        if not os.path.isfile(augmentation_path):
            raise FileNotFoundError(
                "Missing AI-reviewed training augmentation file: {}".format(
                    augmentation_path
                )
            )
        augmentation_metadata = {
            "path": augmentation_path,
            "sha256": _sha256_file(augmentation_path),
            "version": TEXT_AUG_VERSION,
        }

    if configs.suffix is None:
        save_path = os.path.join(
            configs.save_dir,
            "_".join([configs.task, configs.visual_features, str(configs.max_pos_len)]) + ".pkl"
        )
    else:
        save_path = os.path.join(
            configs.save_dir,
            "_".join([
                configs.task,
                configs.visual_features,
                str(configs.max_pos_len),
                configs.suffix
            ]) + ".pkl"
        )

    if os.path.exists(save_path):
        dataset = load_pickle(save_path)
        cached_text_aug = bool(dataset.get("text_aug_enabled", False))
        if cached_text_aug != text_aug_enabled:
            raise RuntimeError(
                "Cache augmentation mode mismatch for {}: cache={}, requested={}. "
                "Choose a separate --suffix and regenerate the cache.".format(
                    save_path, cached_text_aug, text_aug_enabled
                )
            )
        if text_aug_enabled:
            if dataset.get("text_aug_sha256") != augmentation_metadata["sha256"]:
                raise RuntimeError(
                    "The augmentation JSON has changed since this PKL was built. "
                    "Delete only this augmentation PKL and rebuild it."
                )
            if dataset.get("text_aug_version") != TEXT_AUG_VERSION:
                raise RuntimeError(
                    "The cached text augmentation version is incompatible. "
                    "Delete only this augmentation PKL and rebuild it."
                )
            for record in dataset["train_set"]:
                if (
                    "w_ids_candidates" not in record
                    or "c_ids_candidates" not in record
                    or len(record["w_ids_candidates"]) != len(record["c_ids_candidates"])
                    or not record["w_ids_candidates"]
                    or len(record["w_ids_candidates"]) > 3
                    or any(
                        len(word_ids) != len(char_ids)
                        for word_ids, char_ids in zip(
                            record["w_ids_candidates"], record["c_ids_candidates"]
                        )
                    )
                    or record["w_ids_candidates"][0] != record["w_ids"]
                    or record["c_ids_candidates"][0] != record["c_ids"]
                ):
                    raise RuntimeError(
                        "The cached training records do not contain valid encoded "
                        "text candidates. Delete this augmentation PKL and rebuild it."
                    )
        return dataset

    if configs.task == 'charades' or configs.task == 'charadesAM':
        feature_dir = os.path.join('data', 'features', 'charades', 'i3d_video')
    else:
        feature_dir = os.path.join('data', 'features', 'charades', 'c3d_video')

    emb_path = os.path.join('data', 'features', 'glove.840B.300d.txt')
    # load video feature length
    vfeat_lens=new_json
    old_vfeat_lens=old_json
    for vid, vfeat_len in vfeat_lens.items():
        vfeat_lens[vid] = min(configs.max_pos_len, vfeat_len)
    for vid, vfeat_len in old_vfeat_lens.items():
        old_vfeat_lens[vid] = min(configs.max_pos_len, vfeat_len)
    # load data
    if configs.task == 'charades':
        processor = CharadesProcessor()
    elif configs.task == 'activitynet':
        processor = ActivityNetProcessor()
    elif configs.task == 'charadesAM':
        processor = CharadesAMProcessor()
    else:
        raise ValueError('Unknown task {}!!!'.format(configs.task))
    
    train_data, val_data, test_data = processor.convert(data_dir)

    # Load the GloVe vocabulary once. Newly introduced alphabetic tokens in
    # approved candidates must have an existing 840B entry; no new vectors are
    # synthesized and the original UNK initialization remains unchanged.
    emb_vocab = load_glove(emb_path)
    if text_aug_enabled:
        augmentation_metadata = attach_text_augmentations(
            train_data=train_data,
            data_dir=data_dir,
            task=configs.task,
            max_pos_len=configs.max_pos_len,
            emb_vocab=emb_vocab,
        )

    # Augmented words are counted only from train_data. Validation/test remain
    # original-only and keep the existing split and evaluation behavior.
    data_list = [train_data, test_data] if val_data is None else [train_data, val_data, test_data]
    word_dict, char_dict, vectors = vocab_emb_gen(
        data_list, emb_path, emb_vocab=emb_vocab
    )
    
    train_set = dataset_gen(train_data, vfeat_lens, word_dict, char_dict, configs.max_pos_len, 'train')
    val_set = None if val_data is None else dataset_gen(val_data, old_vfeat_lens, word_dict, char_dict,
                                                        configs.max_pos_len, 'val')
    test_set = dataset_gen(test_data, old_vfeat_lens, word_dict, char_dict, configs.max_pos_len, 'test')
    # save dataset
    n_val = 0 if val_set is None else len(val_set)
    dataset = {
        'train_set': train_set,
        'val_set': val_set,
        'test_set': test_set,
        'word_dict': word_dict,
        'char_dict': char_dict,
        'word_vector': vectors,
        'n_train': len(train_set),
        'n_val': n_val,
        'n_test': len(test_set),
        'n_words': len(word_dict),
        'n_chars': len(char_dict),
        'text_aug_enabled': text_aug_enabled,
    }
    if text_aug_enabled:
        dataset.update({
            'text_aug_version': augmentation_metadata['version'],
            'text_aug_file': os.path.basename(augmentation_metadata['path']),
            'text_aug_sha256': augmentation_metadata['sha256'],
            'text_aug_samples_two': sum(
                len(record.get('w_ids_candidates', [])) == 3 for record in train_set
            ),
            'text_aug_samples_one': sum(
                len(record.get('w_ids_candidates', [])) == 2 for record in train_set
            ),
            'text_aug_samples_zero': sum(
                len(record.get('w_ids_candidates', [])) == 1 for record in train_set
            ),
        })
    save_pickle(dataset, save_path)
    return dataset
