import logging
import warnings

import transformers

# Avisos de transformers: dtype de Flash Attention, conversión a bfloat16, tokens PAD/EOS.
transformers.logging.set_verbosity_error()

# Aviso del orden de columnas de sentence-transformers.
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

# Avisos de Flash Attention 4 al compilar sus kernels (aux_data ... JitArgument).
warnings.filterwarnings("ignore", message=r"Argument aux_data", category=UserWarning)

from datasets import load_dataset
import torch

# Load MNLI dataset from GLUE
# 0 = entailment, 1 = neutral, 2 = contradiction
train_dataset = load_dataset("nyu-mll/glue", "mnli", split="train").select(range(50000))
train_dataset = train_dataset.remove_columns("idx")

print(train_dataset[2])

from sentence_transformers import SentenceTransformer

# Use a base model
embedding_model = SentenceTransformer(
     "bert-base-uncased",
     model_kwargs={"attn_implementation": "flash_attention_4","dtype": torch.float32},
)

from sentence_transformers.sentence_transformer import losses

# Define the loss function. In soft-max loss, we will also need to explicitly set the number of labels.
train_loss = losses.SoftmaxLoss(
    model=embedding_model,
    embedding_dimension=embedding_model.get_embedding_dimension(),
    num_labels=3
)

from sentence_transformers.sentence_transformer.evaluation import EmbeddingSimilarityEvaluator

# Create an embedding similarity evaluator for stsb
val_sts = load_dataset('nyu-mll/glue', 'stsb', split='validation')
evaluator = EmbeddingSimilarityEvaluator(
    sentences1=val_sts["sentence1"],
    sentences2=val_sts["sentence2"],
    scores=[score/5 for score in val_sts["label"]],
    main_similarity="cosine",
)

from sentence_transformers.sentence_transformer.training_args import SentenceTransformerTrainingArguments

# Define the training arguments
args = SentenceTransformerTrainingArguments(
    output_dir="base_embedding_model",
    num_train_epochs=1,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=0.1,
    bf16=True,
    eval_steps=100,
    logging_steps=100,
)

from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer

# Train embedding model
trainer = SentenceTransformerTrainer(
    model=embedding_model,
    args=args,
    train_dataset=train_dataset,
    loss=train_loss,
    evaluator=evaluator
)

with torch.autocast("cuda", dtype=torch.bfloat16):
    print(evaluator(embedding_model))

trainer.train()

# Evaluate our trained model
with torch.autocast("cuda", dtype=torch.bfloat16):
    print(evaluator(embedding_model))