"""
Task-01 (fine-tuning): Fine-tune GPT-2 on a custom text dataset.
------------------------------------------------------------------
Put your training text in custom_dataset.txt (one document / paragraph
per line works fine, or just paste in a large body of text). Running
this script will save a fine-tuned model to ./fine_tuned_model, which
generate.py can then load.

NOTE: this is CPU-runnable for small datasets/epochs, but will be slow.
If you have an NVIDIA GPU with CUDA installed, it'll be dramatically faster.
"""

from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    TextDataset,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def load_dataset(file_path: str, tokenizer, block_size: int = 128):
    return TextDataset(
        tokenizer=tokenizer,
        file_path=file_path,
        block_size=block_size,
    )


def main():
    model_name = "gpt2"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_name)

    train_dataset = load_dataset("custom_dataset.txt", tokenizer)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir="./gpt2-finetune-checkpoints",
        overwrite_output_dir=True,
        num_train_epochs=3,          # increase for better results if you have time/data
        per_device_train_batch_size=2,
        save_steps=200,
        save_total_limit=2,
        logging_steps=20,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )

    print("Starting fine-tuning...")
    trainer.train()

    model.save_pretrained("./fine_tuned_model")
    tokenizer.save_pretrained("./fine_tuned_model")
    print("Done. Fine-tuned model saved to ./fine_tuned_model")
    print('Run generate.py with model_dir="./fine_tuned_model" to test it.')


if __name__ == "__main__":
    main()
