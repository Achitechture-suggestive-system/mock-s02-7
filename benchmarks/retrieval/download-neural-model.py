from pathlib import Path
import json
import urllib.request
from huggingface_hub import snapshot_download

root=Path(__file__).resolve().parent
model='sentence-transformers/paraphrase-albert-small-v2'
revision='9d490b476eb5291c7885bb6d4961318740493cf2'
folder=snapshot_download(repo_id=model,revision=revision,cache_dir=str(root/'runs/model-cache'),
    allow_patterns=['config.json','config_sentence_transformers.json','modules.json',
        'sentence_bert_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json',
        'spiece.model','vocab.txt','model.safetensors','1_Pooling/config.json'])
(root/'runs/model.json').write_text(json.dumps({'model_id':model,'revision':revision,'local_path':folder},indent=2),encoding='utf-8')
print(json.dumps({'model_id':model,'revision':revision,'download_complete':True}))
