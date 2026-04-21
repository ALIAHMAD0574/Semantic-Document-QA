import faiss
import numpy as np
import os
import pickle
import json

class VectorStore:
    def __init__(self, dimension=3072, index_path="vector_store.faiss", metadata_path="metadata.pkl"):
        self.dimension = dimension
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.next_id = 0
        self.metadata = {}
        
        if os.path.exists(index_path) and os.path.exists(metadata_path):
            self.index = faiss.read_index(index_path)
            # Check if dimensions match
            if self.index.d != dimension:
                print(f"Index dimension mismatch: found {self.index.d}, expected {dimension}. Resetting index.")
                self.index = faiss.IndexIDMap(faiss.IndexFlatL2(dimension))
                self.metadata = {}
                self.next_id = 0
            else:
                with open(metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
                if os.path.exists(f"{self.metadata_path}.info"):
                    with open(f"{self.metadata_path}.info", 'r') as f:
                        info = json.load(f)
                        self.next_id = info.get("next_id", 0)
        else:
            self.index = faiss.IndexIDMap(faiss.IndexFlatL2(dimension))



    def add_documents(self, chunks, doc_id, title):
        """
        chunks: list of text chunks
        vectors: list of embeddings for these chunks
        doc_id: the document ID
        """
        # Note: vectors must be generated outside and passed here or generated here
        # For simplicity, I'll assume vectors are passed in this method or a similar one
        pass

    def add_vectors(self, vectors, chunks, doc_id, title):
        vectors = np.array(vectors).astype('float32')
        num_vectors = vectors.shape[0]
        
        # Generate IDs for these chunks
        ids = np.arange(self.next_id, self.next_id + num_vectors).astype('int64')
        
        for i, idx in enumerate(ids):
            self.metadata[int(idx)] = {
                "doc_id": doc_id,
                "title": title,
                "content": chunks[i]
            }
        
        print("Vector shape:", vectors.shape)
        print("Index dimension:", self.index.d)

        self.index.add_with_ids(vectors, ids)
        self.next_id += num_vectors
        self.save()

    def search(self, query_vector, k=5):
        query_vector = np.array([query_vector]).astype('float32')
        distances, ids = self.index.search(query_vector, k)
        
        results = []
        for i, idx in enumerate(ids[0]):
            if idx != -1 and idx in self.metadata:
                results.append(self.metadata[idx])
        return results

    def delete_document(self, doc_id):
        # Find all internal IDs associated with this doc_id
        ids_to_remove = [idx for idx, meta in self.metadata.items() if meta['doc_id'] == doc_id]
        
        if not ids_to_remove:
            return False
            
        # FAISS IndexIDMap.remove_ids takes a numpy array of IDs
        self.index.remove_ids(np.array(ids_to_remove).astype('int64'))
        
        # Remove from metadata
        for idx in ids_to_remove:
            del self.metadata[idx]
            
        self.save()
        return True

    def get_all_documents(self):
        docs = {}
        for meta in self.metadata.values():
            docs[meta['doc_id']] = meta['title']
        return [{"id": k, "title": v} for k, v in docs.items()]

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        # Save next_id to a separate small file or include in metadata
        with open(f"{self.metadata_path}.info", 'w') as f:
            json.dump({"next_id": self.next_id}, f)

    def load(self):
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            if os.path.exists(f"{self.metadata_path}.info"):
                with open(f"{self.metadata_path}.info", 'r') as f:
                    info = json.load(f)
                    self.next_id = info.get("next_id", 0)
