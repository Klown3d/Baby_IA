from sklearn.neighbors import KNeighborsClassifier
import numpy as np
import pickle
import os
import json

class KnowledgeBase:
    def __init__(self, knowledge_dir="knowledge"):
        self.knowledge_dir = knowledge_dir
        self.features_path = os.path.join(knowledge_dir, "features.npy")
        self.labels_path = os.path.join(knowledge_dir, "labels.npy")
        self.metadata_path = os.path.join(knowledge_dir, "metadata.json")
        
        self.features = []
        self.labels = []
        self.classifier = None
        self.threshold = 0.65 # Confidence threshold
        
        self.load()

    def load(self):
        if os.path.exists(self.features_path) and os.path.exists(self.labels_path):
            try:
                self.features = list(np.load(self.features_path))
                self.labels = list(np.load(self.labels_path))
                self.rebuild_classifier()
                print(f"Knowledge base loaded: {len(self.labels)} examples.")
            except Exception as e:
                print(f"Error loading knowledge base: {e}")

    def save(self):
        if not os.path.exists(self.knowledge_dir):
            os.makedirs(self.knowledge_dir)
            
        np.save(self.features_path, np.array(self.features))
        np.save(self.labels_path, np.array(self.labels))
        
        metadata = {
            "total_examples": len(self.labels),
            "unique_labels": list(set(self.labels))
        }
        with open(self.metadata_path, "w") as f:
            json.dump(metadata, f)

    def delete_object(self, label):
        """Remove all examples of a specific label and rebuild"""
        new_features = []
        new_labels = []
        for f, l in zip(self.features, self.labels):
            if l != label:
                new_features.append(f)
                new_labels.append(l)
        
        self.features = new_features
        self.labels = new_labels
        self.save()
        self.rebuild_classifier()
        print(f"Object {label} removed from knowledge base.")

    def add_examples(self, feature_vectors, labels):
        """Batch add multiple examples for performance"""
        self.features.extend(feature_vectors)
        self.labels.extend(labels)
        self.save()
        self.rebuild_classifier()

    def add_example(self, feature_vector, label):
        self.add_examples([feature_vector], [label])

    def rebuild_classifier(self):
        if len(self.labels) > 0:
            # We use metric='cosine' as requested for high-dimensional vectors
            self.classifier = KNeighborsClassifier(n_neighbors=min(5, len(self.labels)), metric='cosine')
            self.classifier.fit(self.features, self.labels)

    def predict(self, feature_vector):
        if self.classifier is None:
            return "Unknown", 0.0
            
        # Reshape for sklearn
        x = feature_vector.reshape(1, -1)
        
        # Get distances and indices
        distances, indices = self.classifier.kneighbors(x, n_neighbors=1)
        
        # In cosine distance, 0 is perfect match, 1 is orthogonal
        # We convert to similarity: 1 - distance
        similarity = 1 - distances[0][0]
        
        if similarity >= self.threshold:
            label = self.labels[indices[0][0]]
            return label, similarity
        else:
            return "Unknown", similarity
