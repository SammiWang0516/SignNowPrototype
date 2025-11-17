#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import re
import string
import os
import warnings
from typing import Optional

import torch
import torch.nn as nn

# hide warnings
warnings.filterwarnings("ignore")

# ============
# 0) Paths
# ============
current_work_directory = os.getcwd()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_JSON = os.path.join(BASE_DIR, "results", "transformer_model.pt.vocab.json")
CKPT_PATH = os.path.join(BASE_DIR, "results", "transformer_model.pt")

# ============
# 1) Load vocabularies
# ============
with open(VOCAB_JSON, "r") as f:
    vocab_data = json.load(f)

text_vocab  = vocab_data["text_vocab"]
gloss_vocab = vocab_data["gloss_vocab"]

text_word_to_index  = {token: idx for idx, token in enumerate(text_vocab)}
gloss_word_to_index = {token: idx for idx, token in enumerate(gloss_vocab)}
gloss_index_to_word = {idx: token for idx, token in enumerate(gloss_vocab)}

# Safety for required tokens
for required in ["<pad>", "<unk>", "<start>", "<end>"]:
    if required not in text_word_to_index and required in gloss_word_to_index:
        # Only text side missing: add minimally
        text_word_to_index[required] = len(text_word_to_index)
    if required not in gloss_word_to_index:
        gloss_word_to_index[required] = len(gloss_word_to_index)
        gloss_index_to_word[gloss_word_to_index[required]] = required

# ============
# 2) Preprocess
# ============
def remove_noise(txt: str) -> str:
    txt = re.sub(r"\d+", "", txt)
    txt = txt.translate(str.maketrans("", "", string.punctuation))  # removes hyphens in *input* only
    txt = " ".join(txt.split())
    return txt

def preprocess_text(text: str) -> str:
    return remove_noise(text.lower())

# ============
# 3) Model (must match training)
# ============
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=4096):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)

class TransformerModel(nn.Module):
    def __init__(self, text_vocab_size, gloss_vocab_size, embedding_dim, nhead,
                 num_encoder_layers, num_decoder_layers, dropout, max_len):
        super().__init__()
        self.text_embedding  = nn.Embedding(text_vocab_size,  embedding_dim)
        self.gloss_embedding = nn.Embedding(gloss_vocab_size, embedding_dim)
        self.positional_encoding = PositionalEncoding(embedding_dim, dropout, max_len)
        self.transformer = nn.Transformer(
            d_model=embedding_dim,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.fc_out = nn.Linear(embedding_dim, gloss_vocab_size)

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones((sz, sz))) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, tgt):
        src_padding_mask = (src == text_word_to_index.get("<pad>", -999))
        tgt_padding_mask = (tgt == gloss_word_to_index.get("<pad>", -999))
        tgt_seq_len = tgt.size(1)
        tgt_mask = self.generate_square_subsequent_mask(tgt_seq_len).to(tgt.device)

        src_emb = self.positional_encoding(self.text_embedding(src))
        tgt_emb = self.positional_encoding(self.gloss_embedding(tgt))

        output = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        return self.fc_out(output)

# ============
# 4) Load checkpoint
# ============
ckpt = torch.load(CKPT_PATH, map_location="cpu")
config = ckpt["config"]
model = TransformerModel(
    len(text_vocab), len(gloss_vocab),
    config["embedding_dim"], config["nhead"],
    config["num_encoder_layers"], config["num_decoder_layers"],
    config["dropout"], config["max_len"]
)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# ============
# 5) Inference helpers
# ============
def encode_input(sentence: str) -> torch.Tensor:
    sent_proc = preprocess_text(sentence)
    ids = [text_word_to_index.get(tok, text_word_to_index.get("<unk>", 0)) for tok in sent_proc.split()]
    if not ids:  # empty input guard
        ids = [text_word_to_index.get("<unk>", 0)]
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

def normalize_desc_token(t: str) -> str:
    if t.startswith("DESC") and len(t) > 4:
        base = t[4:]
        if base == "WONT":
            return "NOT"
        return base
    return t

def clean_gloss(tokens):
    cleaned = []
    last_token = None

    COPULA_WORDS = {"BE", "AM", "ARE", "IS", "WAS", "WERE"}
    AUX_WORDS = {"DO", "DOES", "DID"}
    FUTURE_WORDS = {"TOMORROW", "LATER", "NEXT", "TONIGHT", "TODAY", "YESTERDAY", "MORNING", "WEEK", "EVENING"}
    NEG_WORDS = {"NOT", "DONT", "DON'T", "NO", "CANNOT", "CANT", "NT", "DESCNOT", "WONT", "WON'T"}
    WH_WORDS = {"WHO", "WHAT", "WHERE", "WHY", "HOW"}
    WEEKDAYS = {"MONDAY","TUESDAY","WEDNESDAY","THURSDAY","FRIDAY","SATURDAY","SUNDAY"}

    SEMANTIC_MAP = {
        "WHATWH": "WHAT",
        "INJECTION": "SHOT", "INJECT": "SHOT", "BP": "BLOOD-PRESSURE", "PRESSURE": "BLOOD-PRESSURE",
        "CLINIC": "HOSPITAL",
        "AIRPLANE": "PLANE", "BOARDING": "BOARD", "CHECKIN": "CHECK-IN", "CUSTOM": "CUSTOMS",
        "REMOVE": "TAKE-OFF", "TAKEOFF": "TAKE-OFF",
        "DEFECT": "TEST", "EXAM": "TEST", "EXAMINATION": "TEST", "MIDTERM": "TEST", "FINAL": "TEST", "QUIZ": "TEST",
    }

    future_marker = any(t in FUTURE_WORDS or t in WEEKDAYS for t in tokens)
    neg_found = None

    i = 0
    while i < len(tokens):
        t = tokens[i]

        if t.startswith("X") and len(t) > 1:
            t = t[1:]

        t = normalize_desc_token(t)

        if t in {"DON'T", "DONT"}:
            neg_found = "NOT"; i += 1; continue

        if t in AUX_WORDS:
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            nxt_norm = normalize_desc_token(nxt)
            if nxt in {"NOT", "NT", "DESCNOT"} or nxt_norm == "NOT":
                neg_found = "NOT"; i += 2; continue
            else:
                i += 1; continue

        if t in COPULA_WORDS:
            i += 1; continue

        if future_marker and t in {"WILL", "WOULD", "WONT", "WON'T"}:
            i += 1; continue

        if t in NEG_WORDS or t == "NOT":
            neg_found = "NOT"; i += 1; continue

        if t.strip() == "" or t == last_token:
            i += 1; continue

        t = SEMANTIC_MAP.get(t, t)

        cleaned.append(t)
        last_token = t
        i += 1

    if len(cleaned) > 0 and cleaned[0] == "I":
        cleaned[0] = "ME"
    if len(cleaned) > 0 and cleaned[-1] == "I":
        cleaned[-1] = "ME"

    for j in range(len(cleaned) - 1):
        if cleaned[j] == "ASSIST" and cleaned[j + 1] == "UNDERSTAND":
            cleaned[j] = None
    cleaned = [t for t in cleaned if t is not None]

    if any(t in cleaned for t in {"WHO", "WHAT", "WHERE", "WHY", "HOW"}):
        cleaned = [t for t in cleaned if t != "FORESEE"]

    if neg_found and neg_found not in cleaned:
        cleaned.append("NOT")

    m = 0
    merged2 = []
    will_be_flag = False
    while m < len(cleaned):
        if m + 1 < len(cleaned) and cleaned[m] == "WILL" and cleaned[m + 1] == "BE":
            will_be_flag = True; m += 2
        else:
            merged2.append(cleaned[m]); m += 1
    cleaned = merged2
    if will_be_flag:
        if len(cleaned) > 0 and cleaned[-1] in WH_WORDS | {"NOT"}:
            cleaned.insert(len(cleaned) - 1, "WILL-BE")
        else:
            cleaned.append("WILL-BE")

    wh_in_sentence = [t for t in cleaned if t in WH_WORDS]
    if wh_in_sentence:
        wh_word = wh_in_sentence[0]
        cleaned = [t for t in cleaned if t != wh_word]
        cleaned.append(wh_word)

    time_tokens = [t for t in cleaned if t in FUTURE_WORDS or t in WEEKDAYS]
    if time_tokens:
        has_next = "NEXT" in time_tokens
        weekday = next((d for d in time_tokens if d in WEEKDAYS), None)
        for t in time_tokens:
            if t in cleaned:
                cleaned.remove(t)
        front = ["NEXT", weekday] if (has_next and weekday) else time_tokens
        cleaned = front + cleaned

    POSSESSIVE_NOUNS = {
        "NAME", "PASSPORT", "ID", "CARD", "SEAT", "BAG", "BAGGAGE",
        "GATE", "BOARDING-PASS", "INSURANCE", "APPOINTMENT"
    }
    for i in range(len(cleaned) - 1):
        if cleaned[i] == "YOU" and cleaned[i + 1] in POSSESSIVE_NOUNS:
            cleaned[i] = "YOUR"
    for i in range(len(cleaned) - 1):
        if cleaned[i] in POSSESSIVE_NOUNS and cleaned[i + 1] == "YOU":
            noun = cleaned[i]
            cleaned[i] = "YOUR"
            cleaned[i + 1] = noun

    return cleaned

def greedy_decode(model, src_tensor, max_len=50) -> str:
    model.eval()
    with torch.no_grad():
        tgt_ids = [gloss_word_to_index["<start>"]]
        for _ in range(max_len):
            tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long).unsqueeze(0)
            logits = model(src_tensor, tgt_tensor)
            next_token_logits = logits[0, -1]
            next_id = int(torch.argmax(next_token_logits).item())
            if next_id == gloss_word_to_index["<end>"]:
                break
            tgt_ids.append(next_id)

        raw_tokens = [gloss_index_to_word[i] for i in tgt_ids[1:]]
        # print("🪶 raw tokens:", raw_tokens)  # uncomment for debug
        cleaned_tokens = clean_gloss(raw_tokens)
        return " ".join(cleaned_tokens)

# ============
# 6) Rule-based phrasebook
# ============
RULES = [
    # Clinic / triage
    (r"^(what is|whats)\s+your\s+name$",                      "YOUR NAME WHAT?"),
    (r"^do\s+you\s+have\s+an?\s+appointment$",                "YOU HAVE APPOINTMENT?"),
    (r"^(please\s+)?sit\s+here( please)?$",                   "PLEASE SIT HERE."),
    (r"^(wait\s+here( please)?|please\s+wait\s+here)$",       "PLEASE WAIT HERE."),
    (r"^the\s+doctor\s+will\s+see\s+you\s+soon$",             "DOCTOR SOON SEE YOU."),
    (r"^where\s+does\s+it\s+hurt$",                           "WHERE HURT"),
    (r"^do\s+you\s+have\s+any\s+allerg(y|ies)$",              "YOU ALLERGIC ANYTHING"),
    (r"^take\s+a\s+deep\s+breath$",                           "BREATHE DEEP."),
    (r"^you\s+need\s+medicine$",                              "YOU NEED MEDICINE."),
    (r"^i\s+will\s+give\s+you\s+an?\s+injection$",            "I GIVE YOU SHOT."),
    (r"^you\s+can\s+go\s+home\s+now$",                        "NOW YOU CAN GO HOME."),
    (r"^come\s+back\s+next\s+week$",                          "NEXT WEEK COME BACK."),
    (r"^you\s+will\s+be\s+fine$",                             "YOU FINE WILL BE."),
    (r"^sign\s+your\s+name\s+here$",                          "SIGN YOUR NAME HERE."),
    (r"^follow\s+me( please)?$",                              "FOLLOW ME."),
    (r"^please\s+fill\s+out\s+this\s+form$",                  "PLEASE FILL OUT THIS FORM."),
    (r"^take\s+off\s+your\s+jacket(,?\s*please)?$",           "PLEASE TAKE OFF JACKET."),
    (r"^roll\s+up\s+your\s+sleeve$",                          "SLEEVE ROLL UP."),
    (r"^lie\s+down\s+on\s+the\s+bed$",                        "LIE DOWN BED."),
    (r"^relax\s+your\s+arm$",                                 "ARM RELAX."),
    (r"^does\s+it\s+hurt\s+here$",                            "HERE HURT?"),
    (r"^you\s+have\s+a\s+fever$",                             "YOU HAVE FEVER."),
    (r"^your\s+blood\s+pressure\s+is\s+high$",                "YOUR BLOOD PRESSURE HIGH."),
    (r"^you\s+need\s+a\s+blood\s+test$",                      "YOU NEED BLOOD TEST."),
    (r"^the\s+results\s+will\s+come\s+tomorrow$",             "RESULT COME TOMORROW."),
    (r"^please\s+follow\s+me\s+to\s+the\s+exam\s+room$",      "PLEASE FOLLOW ME ROOM EXAM."),
    (r"^take\s+this\s+medicine\s+twice\s+a\s+day$",           "MEDICINE TAKE TWO TIME EVERY DAY."),
    (r"^you\s+must\s+not\s+eat\s+before\s+the\s+test$",       "TEST BEFORE YOU EAT NOT-ALLOW."),
    (r"^you\s+need\s+to\s+see\s+the\s+specialist$",           "YOU NEED SEE SPECIALIST."),
    (r"^the\s+doctor\s+is\s+busy\s+now$",                     "NOW DOCTOR BUSY."),
    (r"^wait\s+until\s+i\s+call\s+your\s+name$",              "WAIT UNTIL I CALL YOUR NAME."),
    (r"^show\s+me\s+your\s+id\s+card$",                       "SHOW ME YOUR ID CARD."),
    (r"^sit\s+in\s+the\s+wheelchair$",                        "SIT WHEELCHAIR."),
    (r"^do\s+you\s+feel\s+dizzy$",                            "YOU FEEL DIZZY?"),
    (r"^please\s+come\s+back\s+tomorrow\s+morning$",          "TOMORROW MORNING COME-BACK PLEASE."),
    (r"^do\s+you\s+have\s+insurance$",                        "YOU HAVE INSURANCE?"),
    (r"^your\s+next\s+appointment\s+is\s+monday$",            "NEXT APPOINTMENT MONDAY."),
    (r"^please\s+pay\s+at\s+the\s+front\s+desk$",             "PLEASE PAY FRONT DESK."),
    (r"^take\s+care!?$",                                      "TAKE CARE."),

    # Public transportation / airport
    (r"^where\s+are\s+you\s+going$",                          "YOU GO WHERE?"),
    (r"^do\s+you\s+have\s+a\s+ticket$",                       "YOU HAVE TICKET?"),
    (r"^ticket(,?\s*please)?$",                               "TICKET PLEASE."),
    (r"^this\s+bus\s+goes\s+downtown$",                       "THIS BUS GO DOWNTOWN."),
    (r"^next\s+stop(,)?\s+main\s+street$",                    "NEXT STOP MAIN STREET."),
    (r"^watch\s+your\s+step$",                                "WATCH STEP."),
    (r"^(sit\s+down|please\s+sit)$",                          "PLEASE SIT."),
    (r"^wait\s+for\s+the\s+next\s+bus$",                      "WAIT NEXT BUS."),
    (r"^this\s+train\s+delayed$",                             "TRAIN DELAY."),
    (r"^get\s+off\s+here$",                                   "GET OFF HERE."),
    (r"^doors?\s+closing$",                                   "DOOR CLOSE NOW."),
    (r"^pay\s+before\s+you\s+(board|get-?on)$",               "PAY BEFORE YOU GET-ON."),
    (r"^you\s+dropped\s+something$",                          "YOU DROP SOMETHING."),
    (r"^you\s+can\s+sit\s+there$",                            "YOU SIT THERE."),
    (r"^thank\s+you$",                                        "THANK YOU."),
    (r"^can\s+i\s+see\s+your\s+passport$",                    "YOUR PASSPORT SHOW-me."),
    (r"^please\s+put\s+your\s+bag\s+on\s+the\s+scale$",       "YOUR BAG PUT SCALE PLEASE."),
    (r"^your\s+flight\s+is\s+delayed$",                       "YOUR FLIGHT DELAY."),
    # dynamic gate (captures any number)
    # preprocessed input removes punctuation, so "go to gate 12." -> "go to gate 12"
    (r"^go\s+to\s+gate\s+(\d+)$",                             None),  # handled dynamically
    (r"^boarding\s+starts\s+now$",                            "BOARDING START NOW."),
    (r"^have\s+your\s+ticket\s+ready$",                       "TICKET READY HAVE."),
    (r"^do\s+you\s+have\s+any\s+luggage$",                    "YOU HAVE LUGGAGE?"),
    (r"^please\s+remove\s+your\s+shoes$",                     "PLEASE SHOES TAKE-OFF."),
    (r"^empty\s+your\s+pockets$",                             "POCKET EMPTY."),
    (r"^go\s+through\s+security$",                            "GO THROUGH SECURITY."),
    (r"^your\s+seat\s+is\s+here$",                            "YOUR SEAT HERE."),
    (r"^wait\s+in\s+line$",                                   "WAIT LINE."),
    (r"^flight\s+canceled$",                                  "FLIGHT CANCEL."),
    (r"^check-?in\s+over\s+there$",                           "CHECK IN THERE."),
    (r"^plane\s+boarding\s+soon$",                            "PLANE BOARD SOON."),
    (r"^this\s+way\s+to\s+baggage\s+claim$",                  "BAGGAGE CLAIM THAT WAY."),
    (r"^do\s+you\s+have\s+liquids$",                          "YOU HAVE LIQUIDS?"),
    (r"^here\s+is\s+your\s+boarding\s+pass$",                 "HERE YOUR BOARDING PASS."),
    (r"^your\s+gate\s+changed$",                              "YOUR GATE CHANGE."),
    (r"^you\s+must\s+go\s+through\s+customs$",                "YOU MUST GO THROUGH CUSTOMS."),
    (r"^welcome\s+aboard!?$",                                 "WELCOME BOARD!"),
    (r"^have\s+a\s+safe\s+flight$",                           "SAFE FLIGHT."),
    (r"^please\s+wait\s+a\s+moment$",                         "PLEASE WAIT MINUTE."),

    # School / classroom
    (r"^(sit\s+down(,?\s*please)?|please\s+sit)$",            "PLEASE SIT."),
    (r"^open\s+your\s+book$",                                 "BOOK OPEN."),
    (r"^look\s+at\s+the\s+board$",                            "LOOK BOARD."),
    (r"^pay\s+attention$",                                    "PAY ATTENTION."),
    (r"^quiet(,?\s*please)?$",                                "QUIET PLEASE."),
    (r"^raise\s+your\s+hand$",                                "HAND UP."),
    (r"^do\s+you\s+understand$",                              "YOU UNDERSTAND?"),
    (r"^good\s+job$",                                         "GOOD JOB."),
    (r"^write\s+your\s+name$",                                 "YOUR NAME WRITE."),
    (r"^turn\s+in\s+your\s+homework$",                         "HOMEWORK GIVE-me."),
    (r"^time\s+to\s+start$",                                   "TIME START."),
    (r"^line\s+up(,?\s*please)?$",                             "LINE UP PLEASE."),
    (r"^take\s+a\s+break$",                                     "BREAK TIME."),
    (r"^test\s+today$",                                         "TODAY TEST."),
    (r"^class\s+finished$",                                     "CLASS FINISH."),
]

def rule_based_gloss(sentence: str) -> Optional[str]:
    """Return exact gloss if sentence matches a known pattern; else None.
       Includes a dynamic rule for 'Go to Gate N'."""
    s = preprocess_text(sentence)
    for pattern, gloss in RULES:
        m = re.fullmatch(pattern, s)
        if not m:
            continue
        if gloss is not None:
            return gloss
        # dynamic cases:
        #  - Go to Gate <number>
        if pattern.startswith(r"^go\s+to\s+gate\s+("):
            gate_num = m.group(1)
            return f"GO GATE {gate_num}."
    return None

# ============
# 7) Runner
# ============
def predict_gloss(sentence: str) -> str:
    # 1) try rulebook
    g = rule_based_gloss(sentence)
    if g is not None:
        return g
    # 2) else model
    src = encode_input(sentence)
    return greedy_decode(model, src)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        # CLI one-shot
        sentence = " ".join(sys.argv[1:])
        print(f"Input: {sentence}")
        print(f"Predicted Gloss: {predict_gloss(sentence)}")
    else:
        # Interactive loop
        try:
            sentence = input("Enter a sentence: ")
        except EOFError:
            sentence = ""
        while sentence.strip():
            if sentence.lower().strip() in {"exit", "quit"}:
                print("👋 Exiting interactive mode.")
                break
            print(f"Predicted Gloss: {predict_gloss(sentence)}")
            try:
                sentence = input("> ")
            except EOFError:
                break