# import tiktoken
# import os
# import pandas as pd
# import numpy as np
# import ollama




# class Embedder:

#     def __init__(self,config):
#         self.EMBEDDING_MODEL = config["EMBEDDING_MODEL"]
#         self.AVG = config["AVG"]
#         self.TABLES_URL = config["BASE_PATH"] / f"CTA-SCH-R{config['ROUND']}/Round{config['ROUND']}-SOTAB-CTA-SCH-Tables"
#         self.BOTH_EMBS = config["BOTH_EMBS"]


#     def truncate_to_tokens(self, text, max_tokens=7500, model="gpt-4o-mini"):
#         encoding = tiktoken.encoding_for_model(model)
#         # 1. Convert text → tokens
#         tokens = encoding.encode(text)
#         # 2. Cut to first N tokens
#         truncated_tokens = tokens[:max_tokens]
#         # 3. Convert back → text
#         return encoding.decode(truncated_tokens)
    
#     def get_embedding(self, df, gt_row):

#         column_text, col_name, col_data = self.get_essential_info(df, gt_row)
#         try:
#             response = ollama.embed(
#             model=self.EMBEDDING_MODEL,
#             input=column_text
#             )
#             if not self.AVG:
#                 embedding = response['embeddings'][0]
#             else:
#                 embeddings = response["embeddings"]
#                 embedding = np.mean(embeddings, axis=0).tolist()
#         except Exception as e:
#             print(f"⚠️ Embedding failed for column '{col_name}': {e} and gt_row {gt_row}")
#             embedding = [0] * 768
#             if self.EMBEDDING_MODEL == "snowflake-arctic-embed2:568m":
#                 embedding = [0] * 1024
            
#             #embedding = None

#         #print(embedding)
#         return embedding, col_data
    


#     def get_essential_info(self, df, gt_row):

#         table_path = os.path.join(self.TABLES_URL, df["table"][gt_row])
#         table = pd.read_json(table_path,compression="gzip",lines=True)

#         col_name = df["header"][gt_row]
#         col_num = df["col"][gt_row]
#         col_data = table.iloc[:40, col_num]
#         column_text = col_data.dropna().astype(str).tolist()
#         #column_text = column_text * 2

#         if len(column_text) == 0:
#             col_data = table.iloc[:, col_num]
#             column_text = col_data.dropna().astype(str).tolist()

#         if not self.AVG:
#             column_text = " | ".join(column_text)
#             column_text = self.truncate_to_tokens(column_text, 7500)
#         # else:
#         #     column_text = self.truncate_to_tokens(column_text, 7500)
        
        
#         return column_text, col_name, col_data
        



#This is fo the adapted version
import tiktoken
import os
from pathlib import Path

import pandas as pd
import numpy as np
import ollama
import torch
import torch.nn as nn


class ResidualAdapter(nn.Module):
    # def __init__(self, dimension, hidden_multiplier=1.0):
    #     super().__init__()

    #     hidden_dimension = int(dimension * hidden_multiplier)

    #     self.network = nn.Sequential(
    #         nn.Linear(dimension, hidden_dimension),
    #         nn.ReLU(),
    #         nn.Linear(hidden_dimension, dimension),
    #     )

    # def forward(self, x):
    #     return x + self.network(x)
    def __init__(self, dim):
        super().__init__()

        self.net1 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

        self.net2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

        # Keep the identity initialization
        nn.init.zeros_(self.net1[-1].weight)
        nn.init.zeros_(self.net1[-1].bias)

        nn.init.zeros_(self.net2[-1].weight)
        nn.init.zeros_(self.net2[-1].bias)

    def forward(self, x):
        x = x + self.net1(x)
        x = x + self.net2(x)
        return x


class Embedder:

    def __init__(self, config):
        self.EMBEDDING_MODEL = config["EMBEDDING_MODEL"]
        self.AVG = config["AVG"]
        self.TABLES_URL = (
            config["BASE_PATH"]
            / f"CTA-SCH-R{config['ROUND']}/Round{config['ROUND']}"
            "-SOTAB-CTA-SCH-Tables"
        )
        self.BOTH_EMBS = config["BOTH_EMBS"]

        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

        # self.ADAPTER_PATH = Path(
        #     "/home/kpanag/vscode/cta_full_pipeline/adapter"
        #     "/combined_adapter.pt"
        # )
        self.ADAPTER_PATH = config["BASE_PATH"] / f"CTA-SCH-R{config['ROUND']}/supplementary_files/combined_adapter_{config['EMBEDDING_MODEL']}_AVG-{config['AVG']}.pt"

        self.adapter = self._load_adapter()

    def _load_adapter(self):
        if not self.ADAPTER_PATH.exists():
            print("Adapter not found; using original embeddings.")
            return None

        checkpoint = torch.load(
            self.ADAPTER_PATH,
            map_location=self.DEVICE,
            weights_only=False,
        )

        dimension = checkpoint["embedding_dimension"]

        adapter = ResidualAdapter(dimension).to(self.DEVICE)
        adapter.load_state_dict(checkpoint["model_state_dict"])
        adapter.eval()

        print("Loaded adapter:", self.ADAPTER_PATH)
        return adapter

    def _apply_adapter(self, embedding):
        if self.adapter is None:
            return embedding

        embedding_tensor = torch.tensor(
            embedding,
            dtype=torch.float32,
            device=self.DEVICE,
        ).unsqueeze(0)

        with torch.no_grad():
            adapted_embedding = self.adapter(embedding_tensor)

        return adapted_embedding.squeeze(0).cpu().numpy().tolist()

    def truncate_to_tokens(
        self,
        text,
        max_tokens=7500,
        model="gpt-4o-mini",
    ):
        encoding = tiktoken.encoding_for_model(model)
        tokens = encoding.encode(text)
        truncated_tokens = tokens[:max_tokens]
        return encoding.decode(truncated_tokens)

    def get_embedding(self, df, gt_row, adapt=False):
        column_text, col_name, col_data = self.get_essential_info(
            df,
            gt_row,
        )

        try:
            response = ollama.embed(
                model=self.EMBEDDING_MODEL,
                input=column_text,
            )

            if not self.AVG:
                embedding = response["embeddings"][0]
            else:
                embeddings = response["embeddings"]
                embedding = np.mean(embeddings, axis=0).tolist()

            # Apply the trained adapter exactly once.
            if adapt:
                embedding = self._apply_adapter(embedding)

        except Exception as e:
            print(
                f"⚠️ Embedding failed for column '{col_name}': "
                f"{e} and gt_row {gt_row}"
            )

            # dimension = 1024 if (
            #     self.EMBEDDING_MODEL
            #     == "snowflake-arctic-embed2:568m"
            #     or self.EMBEDDING_MODEL
            #     == "bge-m3:567m"
            # ) else 768
            if self.EMBEDDING_MODEL in ("snowflake-arctic-embed2:568m", "bge-m3:567m"):
                dimension = 1024
            elif self.EMBEDDING_MODEL == "qwen3-embedding:4b":
                dimension = 2560
            else:
                dimension = 768

            embedding = [0.0] * dimension

        return embedding, col_data

    def get_essential_info(self, df, gt_row):
        table_path = os.path.join(
            self.TABLES_URL,
            df["table"][gt_row],
        )

        table = pd.read_json(
            table_path,
            compression="gzip",
            lines=True,
        )

        col_name = df["header"][gt_row]
        col_num = df["col"][gt_row]
        col_data = table.iloc[:40, col_num]

        column_text = col_data.dropna().astype(str).tolist()

        if len(column_text) == 0:
            col_data = table.iloc[:, col_num]
            column_text = col_data.dropna().astype(str).tolist()

        if not self.AVG:
            column_text = " | ".join(column_text)
            column_text = self.truncate_to_tokens(
                column_text,
                7500,
            )

        return column_text, col_name, col_data

 