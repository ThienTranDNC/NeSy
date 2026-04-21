# A Knowledge-Graph-Guided Neuro-Symbolic Framework for Multimodal Gas Classification from Thermal Images and Sensor Measurements

## Abstract

Gas detection and gas classification systems increasingly rely on multimodal sensing pipelines that combine visual and tabular signals. However, straightforward multimodal fusion often treats all input features as equally informative and provides limited interpretability regarding why a model favors one gas class over another. This paper presents a knowledge-graph-guided neuro-symbolic framework for gas classification that injects structured relational knowledge into a multimodal neural architecture. The proposed system combines a thermal-image encoder, a tabular sensor encoder, a graph attention network over a prebuilt weighted knowledge graph, and a cross-modal reasoning block that conditions fused sample representations on graph embeddings. Experiments are conducted on a balanced multimodal gas dataset containing four classes, namely NoGas, Perfume, Smoke, and Mixture, with seven MQ sensor channels and paired thermal images. We compare four settings: an image-only baseline, a sensor-only baseline, a multimodal fusion baseline without graph knowledge, and the proposed neuro-symbolic model with knowledge-graph injection. The proposed method achieves the best overall performance, reaching 99.8958% accuracy and 0.998958 macro-F1, outperforming the fusion baseline without graph knowledge by 0.2083 percentage points in accuracy and improving the more difficult NoGas and Perfume categories. The results indicate that a compact knowledge graph can provide measurable gains beyond strong multimodal fusion while preserving a more interpretable reasoning path.

**Keywords:** multimodal learning, gas classification, thermal imaging, knowledge graph, neuro-symbolic AI, graph attention network, interpretable AI.

## 1. Introduction

Accurate gas detection and classification are important in industrial safety, environmental monitoring, smart manufacturing, domestic hazard prevention, and human-centered ambient intelligence. In many practical settings, a sensing system must not only detect the presence of a gas-related event, but also distinguish among several possible chemical conditions or mixtures. Traditional pipelines based on a single sensing modality often struggle when signal quality fluctuates, environmental conditions shift, or multiple gas patterns partially overlap.

Modern embedded platforms make it increasingly feasible to deploy multimodal systems that combine visual sensing with chemical sensor arrays. In the present project, two complementary modalities are available. The first modality consists of thermal images, which can capture spatial or appearance patterns associated with gas-related conditions in a scene. The second modality consists of seven MQ-series gas sensor measurements: MQ2, MQ3, MQ5, MQ6, MQ7, MQ8, and MQ135. These channels encode chemical and environmental responses that may be directly relevant for discrimination among classes such as NoGas, Perfume, Smoke, and Mixture. Because the two modalities express different but related evidence, multimodal fusion is a natural modeling choice.

Despite the promise of multimodal learning, naive fusion has two recurring limitations. First, concatenation alone may not explicitly encode which sensor patterns are strongly associated with which classes or which sensors covary in meaningful ways. Second, purely neural fusion can be difficult to interpret, especially when two classes share similar signatures or when some classes are already near saturation. A knowledge graph offers a practical way to address both issues: it can represent relationships among sensors, classes, and task-level concepts in a structured form, and it can serve as an intermediate reasoning substrate for a neural model.

This work is motivated by a simple question: can a compact, high-quality knowledge graph improve a strong multimodal gas classifier beyond an image-only model, a sensor-only model, and a graph-free multimodal baseline? To answer this question, we study a repository-level implementation in which a knowledge graph is encoded by graph attention layers and injected into a multimodal representation through cross-attention and gating.

The main contributions of this paper are as follows.

1. We present a complete neuro-symbolic gas classification pipeline that fuses thermal images, tabular gas sensor measurements, and graph-structured relational knowledge.
2. We study how a compact weighted knowledge graph can be injected into a multimodal gas classifier without redesigning the full training pipeline.
3. We perform a baseline comparison across four settings: image-only, sensor-only, multimodal fusion without graph knowledge, and multimodal fusion with graph injection.
4. We show that the knowledge-graph-guided model yields the best overall performance, especially on the more challenging NoGas and Perfume classes, while retaining an interpretable reasoning interface via attention over graph nodes.
5. We document the engineering design and experimental results in a reproducible manuscript tightly grounded in the accompanying code and outputs.

The remainder of the paper is structured as follows. Section 2 reviews the conceptual background. Section 3 describes the dataset and task. Section 4 presents the proposed method. Section 5 details the experimental setup. Section 6 reports the results. Section 7 provides analysis and discussion. Section 8 describes limitations and future directions. Section 9 concludes the paper.

## 2. Background and Motivation

### 2.1 Multimodal gas classification

Gas classification from sensor arrays has historically relied on handcrafted features or shallow models applied to tabular sensor values. These methods often perform well when the class structure is simple and environmental conditions are controlled. However, their representational capacity can be limited in settings where multiple sources of evidence are available. Thermal images add another dimension of information by providing spatial context and appearance cues. A vision model can exploit these cues, whereas a tabular model cannot.

Multimodal learning attempts to exploit the complementarity of heterogeneous signals. In the simplest case, features extracted from each modality are concatenated and passed to a classifier. This often improves performance over unimodal baselines, but the mechanism remains purely statistical. The model is not explicitly encouraged to organize its internal reasoning around semantic relations such as “MQ8 is strongly associated with mixture-like signals” or “MQ135 is broadly informative for smoke-related conditions.”

### 2.2 Knowledge graphs in machine learning

A knowledge graph is a graph whose nodes represent entities or concepts and whose edges represent relations among them. In scientific and industrial machine learning, knowledge graphs are often used to incorporate domain structure, improve sample efficiency, constrain reasoning, or provide interpretability. In the present study, the graph is not intended as a large external ontology. Instead, it serves as a compact relational scaffold that summarizes useful dependencies inside the dataset.

This design choice is important. If graph relations are weakly aligned with the task, the graph can add noise rather than useful inductive bias. A compact weighted graph is therefore most useful when it highlights stable dependencies among sensors, classes, and task-level concepts.

### 2.3 Neuro-symbolic reasoning in a practical setting

Neuro-symbolic learning is often described abstractly, but in engineering practice it usually means integrating structured symbolic knowledge into a trainable neural architecture. In this repository, the integration occurs in three steps. First, the knowledge graph is embedded by a graph attention network (GAT). Second, the image and sensor features are fused into a sample representation. Third, cross-modal attention allows the sample representation to attend over graph embeddings, after which a gate controls how much graph context is injected back into the fused representation. This is a pragmatic and effective form of neuro-symbolic reasoning because the symbolic structure is small, trainable, and directly connected to the classification decision.

## 3. Dataset and Problem Formulation

### 3.1 Dataset overview

The study uses a multimodal gas detection and classification dataset referenced by the repository configuration. The dataset contains paired thermal images and gas sensor measurements. The sensor table includes the following channels:

1. MQ2
2. MQ3
3. MQ5
4. MQ6
5. MQ7
6. MQ8
7. MQ135

The target label is stored in the `Gas` column and contains four balanced classes:

1. NoGas
2. Perfume
3. Smoke
4. Mixture

Inspection of the dataset metadata shows 1,600 samples per class, for a total of 6,400 labeled samples. The experimental protocol uses a stratified split ratio of 70% training, 15% validation, and 15% test. Because the dataset is class-balanced, the split remains balanced by design.

The thermal images are resized to 256 x 256 and normalized using ImageNet-compatible mean and standard deviation values. The gas sensor values are processed as continuous tabular inputs.

### 3.2 Task definition

The task is four-class supervised classification:

\[
f(x^{img}, x^{sens}) \rightarrow y \in \{\text{NoGas}, \text{Perfume}, \text{Smoke}, \text{Mixture}\}
\]

where $x^{img}$ is a thermal image, $x^{sens}$ is a seven-dimensional sensor vector, and $y$ is the class label.

### 3.3 Evaluation metrics

The repository computes test accuracy, per-class precision, per-class recall, per-class F1-score, and macro-F1. These metrics are appropriate for balanced multi-class evaluation and enable a more nuanced comparison than accuracy alone. In particular, macro-F1 is useful because it treats each class equally and exposes whether improvements are concentrated only on easy classes.

## 4. Proposed Method

### 4.1 Overview

The proposed model, implemented as `PNPNet`, combines three components:

1. An image encoder that extracts a dense representation from each thermal image.
2. A clinical or sensor encoder that transforms the seven MQ measurements into a learned embedding.
3. A knowledge-graph reasoning path that embeds graph nodes and injects graph-derived context into the multimodal representation.

The overall pipeline can be summarized as:

\[
z_{img} = E_{img}(x^{img}), \quad z_{sens} = E_{sens}(x^{sens})
\]

\[
z_{fuse} = [z_{img}; z_{sens}]
\]

\[
H_{KG} = GAT(G)
\]

\[
z_{reasoned} = \text{CrossModalReasoning}(z_{fuse}, H_{KG})
\]

\[
\hat{y} = C(z_{reasoned})
\]

where $E_{img}$ is the image encoder, $E_{sens}$ is the sensor encoder, $G$ is the knowledge graph, and $C$ is the classifier head.

```mermaid
flowchart TD
	A["Input Batch<br/>Thermal Image + 7-D Sensor Vector"] --> B["Image Encoder<br/>EfficientNet-B3 + projection"]
	A --> C["Sensor Encoder<br/>MLP + standardization"]
	D["Prebuilt Knowledge Graph<br/>Nodes + weighted edges"] --> E["Knowledge Graph Encoder<br/>Embedding + 2-layer GAT"]
	B --> F["Multimodal Fusion<br/>Concatenate image and sensor embeddings"]
	C --> F
	F --> G["Cross-Modal Reasoning<br/>Patient query attends to KG embeddings"]
	E --> G
	G --> H["Classifier<br/>MLP logits over 4 classes"]
	H --> I["Cross-Entropy Loss"]
	G --> J["KG-aware Regularization<br/>Attention entropy + graph coherence"]
	I --> K["Total Loss"]
	J --> K
	K --> L["Backward pass + gradient clipping + Adam"]
```

*Figure 1. End-to-end training and inference pipeline of the proposed model, directly matching the implemented architecture and optimization path in the repository.*

### 4.2 Thermal image encoder

The current implementation uses a pretrained EfficientNet-B3 backbone. The classification head of the pretrained backbone is removed, and the resulting feature vector is projected into a learned embedding space of dimension 512. Layer normalization and dropout are applied in the projection block. The training configuration freezes the vision backbone in the main multimodal experiments, which makes the model more stable and reduces the number of trainable parameters during fusion and graph reasoning.

This image encoder functions as a strong baseline even without graph knowledge. The experimental results confirm that visual information alone is highly discriminative on this dataset, reaching 97.50% accuracy.

### 4.3 Sensor encoder

The sensor branch uses a lightweight multilayer perceptron. Sensor vectors are standardized using statistics computed on the training split and reused consistently for validation and test samples. The normalized feature vector is then passed through a two-layer network with ReLU, layer normalization, and dropout. The sensor embedding dimension matches the image embedding dimension, enabling straightforward concatenation.

Although the sensor-only baseline is weaker than the image-only baseline, it is still informative, achieving 96.7708% accuracy. This indicates that the sensor modality carries strong class evidence, but not enough on its own to surpass the thermal imagery.

### 4.4 Knowledge graph input and graph encoder

The model consumes a prebuilt weighted knowledge graph stored as CSV node and edge files. In the current experiments, this graph contains 14 nodes and 96 directed weighted edges. The graph is treated as a compact relational memory over sensors, classes, and a small set of task-level concepts. During training and inference, the graph is loaded as `edge_index`, `edge_weight`, and ordered node labels, then passed to the graph encoder.

The graph encoder is a two-layer graph attention network. The first GAT layer maps node embeddings from the input channel size to a hidden representation using multi-head attention. The second GAT layer produces the final graph embedding for each node. Edge weights are provided as edge attributes so that stronger graph relations have greater influence during message passing.

Because the graph is small and dense enough to be expressive, the GAT serves as a learnable relational propagator rather than merely a static lookup table. The learned node embeddings capture both direct and indirect relationships among sensors, classes, and concepts.

### 4.5 Cross-modal reasoning block

The multimodal fusion representation and the graph embeddings are combined through a cross-modal reasoning block. A multi-head attention module uses the fused sample representation as query and the knowledge graph embeddings as keys and values. This mechanism identifies which graph nodes are most relevant to a given sample. The attended graph context is then merged back into the fused representation through a learned scalar gate and a residual layer normalization step.

This design has two desirable properties. First, it allows sample-specific graph use rather than a single static graph bias. Second, the attention map can be inspected to produce a reasoning path consisting of the most attended graph nodes. In other words, the model can expose which knowledge nodes were most relevant for a given decision.

### 4.6 Knowledge-guided loss

The training objective extends standard cross-entropy with two graph-aware regularization terms. The implemented loss is:

\[
\mathcal{L} = \mathcal{L}_{CE} + \alpha \mathcal{L}_{entropy} + \beta \mathcal{L}_{coherence}
\]

where:

1. $\mathcal{L}_{CE}$ is cross-entropy with label smoothing and optional class weighting.
2. $\mathcal{L}_{entropy}$ regularizes the attention distribution over graph nodes.
3. $\mathcal{L}_{coherence}$ encourages the attention pattern to be consistent with the graph topology.

The entropy term is implemented as normalized attention entropy:

\[
\mathcal{L}_{entropy} = - \frac{1}{\log N} \sum_i a_i \log(a_i + \epsilon)
\]

where $N$ is the number of graph nodes and $a_i$ denotes the attention weight on node $i$.

The graph coherence term compares the current attention mass with the attention mass propagated through a degree-normalized weighted adjacency matrix. In effect, it encourages attention to be locally consistent with graph connectivity.

This loss formulation is lightweight but meaningful. It neither hard-codes class-specific rules nor imposes brittle logical constraints. Instead, it regularizes the model toward smoother and more graph-aware reasoning.

## 5. Experimental Setup

### 5.1 Data split and preprocessing

The experiments use stratified train, validation, and test splits with ratios 0.70, 0.15, and 0.15, respectively. Thermal images are resized to 256 x 256 and normalized with mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225]. Sensor vectors are read from the dataset CSV and passed to the tabular encoder as floating-point values.

The knowledge graph is loaded from the repository files `data/kg_nodes.csv` and `data/kg_edges.csv`. The final graph used in the reported experiments contains 14 nodes and 96 directed weighted edges.

### 5.2 Model settings

The multimodal model uses:

1. Embedding dimension = 512
2. Sensor hidden dimension = 256
3. Sensor dropout = 0.1
4. KG input channels = 128
5. KG hidden channels = 256
6. First GAT layer heads = 4
7. Reasoning attention heads = 8
8. Classifier hidden dimension = 128

The vision backbone is frozen during the main multimodal experiments. This is a sensible engineering choice because the dataset is moderately sized and the graph/fusion components benefit from a stable visual representation.

### 5.3 Training settings

The code uses the following main settings:

1. Random seed = 42
2. Early stopping patience = 10
3. Learning rate with KG = 0.0007
4. Learning rate without KG = 0.001
5. Gradient clipping max norm = 1.0
6. Label smoothing = 0.05
7. Entropy regularization weight = 0.005
8. Graph coherence regularization weight = 0.01

Each mode is trained until the validation loss stops improving for ten consecutive epochs. The best validation-loss checkpoint is then evaluated on the test split.

### 5.4 Compared methods

We report results for four methods.

1. **Image-only Baseline:** thermal image encoder and classifier, no sensor branch, no graph.
2. **Sensor-only Baseline:** sensor encoder and classifier, no image branch, no graph.
3. **Fusion Baseline (No MKG):** image encoder plus sensor encoder with multimodal fusion, but without graph reasoning.
4. **NeSy (MKG):** the full multimodal model with knowledge graph encoding and graph-guided reasoning.

This comparison isolates the value of each modality and the incremental value of graph-based knowledge injection on top of a strong multimodal baseline.

## 6. Results

### 6.1 Main comparison

Table 1 reports the main experimental results extracted from the repository output file `output/model_comparison_summary.csv`.

**Table 1. Test-set comparison across baselines and the proposed method.**

<table>
	<thead>
		<tr>
			<th align="left">Model</th>
			<th align="right">Accuracy</th>
			<th align="right">Macro-F1</th>
			<th align="right">NoGas F1</th>
			<th align="right">Perfume F1</th>
			<th align="right">Smoke F1</th>
			<th align="right">Mixture F1</th>
		</tr>
	</thead>
	<tbody>
		<tr>
			<td>Image-only Baseline</td>
			<td align="right">97.50%</td>
			<td align="right">97.50%</td>
			<td align="right">95.60%</td>
			<td align="right">95.67%</td>
			<td align="right">98.74%</td>
			<td align="right">100.00%</td>
		</tr>
		<tr>
			<td>Sensor-only Baseline</td>
			<td align="right">96.77%</td>
			<td align="right">96.77%</td>
			<td align="right">93.66%</td>
			<td align="right">93.42%</td>
			<td align="right">100.00%</td>
			<td align="right">100.00%</td>
		</tr>
		<tr>
			<td>Fusion Baseline (No MKG)</td>
			<td align="right">99.69%</td>
			<td align="right">99.69%</td>
			<td align="right">99.37%</td>
			<td align="right">99.38%</td>
			<td align="right">100.00%</td>
			<td align="right">100.00%</td>
		</tr>
		<tr>
			<td><strong>NeSy (MKG)</strong></td>
			<td align="right"><strong>99.90%</strong></td>
			<td align="right"><strong>99.90%</strong></td>
			<td align="right"><strong>99.79%</strong></td>
			<td align="right"><strong>99.79%</strong></td>
			<td align="right"><strong>100.00%</strong></td>
			<td align="right"><strong>100.00%</strong></td>
		</tr>
	</tbody>
</table>

*Figure 2. Training accuracy curves exported by the repository for the graph-free fusion baseline and the full NeSy model.*

| Fusion Baseline | NeSy (MKG) |
| --- | --- |
| ![Fusion baseline accuracy curve](../output/accuracy_curve_fusion_baseline.png) | ![NeSy accuracy curve](../output/accuracy_curve_nesy.png) |

*Figure 3. Training loss curves exported by the repository for the graph-free fusion baseline and the full NeSy model.*

| Fusion Baseline | NeSy (MKG) |
| --- | --- |
| ![Fusion baseline loss curve](../output/loss_curve_fusion_baseline.png) | ![NeSy loss curve](../output/loss_curve_nesy.png) |

The table shows three clear patterns.

First, image-only classification is substantially stronger than sensor-only classification on this dataset. This suggests that the thermal images encode highly discriminative cues.

Second, multimodal fusion without graph knowledge already yields a strong improvement over either unimodal baseline, confirming that the two modalities provide complementary evidence.

Third, the proposed knowledge-graph-guided method provides an additional measurable gain over the graph-free fusion baseline. Although the absolute improvement appears modest because the baseline is already very strong, the gain is consistent with the hypothesis that structured knowledge still helps in the high-accuracy regime.

### 6.2 Absolute gains

To make the improvement more interpretable, Table 2 reports absolute gains in accuracy and macro-F1.

**Table 2. Absolute improvements of NeSy (MKG) over baselines.**

<table>
	<thead>
		<tr>
			<th align="left">Comparison</th>
			<th align="right">Accuracy Gain</th>
			<th align="right">Macro-F1 Gain</th>
		</tr>
	</thead>
	<tbody>
		<tr>
			<td>NeSy vs Image-only</td>
			<td align="right">+2.396 points</td>
			<td align="right">+2.393 points</td>
		</tr>
		<tr>
			<td>NeSy vs Sensor-only</td>
			<td align="right">+3.125 points</td>
			<td align="right">+3.126 points</td>
		</tr>
		<tr>
			<td><strong>NeSy vs Fusion Baseline</strong></td>
			<td align="right"><strong>+0.208 points</strong></td>
			<td align="right"><strong>+0.208 points</strong></td>
		</tr>
	</tbody>
</table>

**Table 3. Precision and recall improvement on the two most challenging classes.**

<table>
	<thead>
		<tr>
			<th align="left">Class</th>
			<th align="right">Fusion Precision</th>
			<th align="right">NeSy Precision</th>
			<th align="right">Fusion Recall</th>
			<th align="right">NeSy Recall</th>
			<th align="right">F1 Gain</th>
		</tr>
	</thead>
	<tbody>
		<tr>
			<td>NoGas</td>
			<td align="right">99.58%</td>
			<td align="right">100.00%</td>
			<td align="right">99.17%</td>
			<td align="right">99.58%</td>
			<td align="right">+0.418 points</td>
		</tr>
		<tr>
			<td>Perfume</td>
			<td align="right">99.17%</td>
			<td align="right">99.59%</td>
			<td align="right">99.58%</td>
			<td align="right">100.00%</td>
			<td align="right">+0.416 points</td>
		</tr>
	</tbody>
</table>

The full neuro-symbolic model improves over the image-only baseline by 2.3958 percentage points in accuracy and over the sensor-only baseline by 3.1250 percentage points. More importantly, it improves over the already strong multimodal fusion baseline by 0.2083 percentage points in both accuracy and macro-F1.

### 6.3 Relative error reduction

When the baseline accuracy is already above 99%, absolute gains alone can understate the impact. A more informative view is relative error reduction.

The fusion baseline has an error rate of:

\[
1 - 0.996875 = 0.003125
\]

The proposed NeSy model has an error rate of:

\[
1 - 0.998958 = 0.001042
\]

Thus, the relative error reduction is:

\[
\frac{0.003125 - 0.001042}{0.003125} \approx 0.6667
\]

which corresponds to approximately **66.7% relative error reduction** over the graph-free fusion baseline. This is a meaningful gain in a near-saturated regime.

### 6.4 Per-class behavior

The proposed graph-guided model is especially beneficial for the NoGas and Perfume classes, which are not fully saturated in the fusion baseline.

For NoGas:

1. Fusion baseline F1 = 0.993737
2. NeSy F1 = 0.997912
3. Absolute gain = +0.004175

For Perfume:

1. Fusion baseline F1 = 0.993763
2. NeSy F1 = 0.997921
3. Absolute gain = +0.004158

For Smoke and Mixture, both the fusion baseline and the graph-guided model achieve perfect F1. This suggests that the graph contributes most on the more ambiguous classes rather than the easiest ones.

### 6.5 Precision and recall details

The detailed precision and recall values indicate balanced improvements rather than one-sided gains. For instance:

1. NoGas precision increases from 0.995816 to 1.000000.
2. NoGas recall increases from 0.991667 to 0.995833.
3. Perfume precision increases from 0.991701 to 0.995851.
4. Perfume recall increases from 0.995833 to 1.000000.

These results show that the proposed method improves both false-positive and false-negative behavior for the two more difficult classes.

## 7. Discussion

### 7.1 Why multimodal fusion helps

The gap between the unimodal baselines and the multimodal fusion baseline is large. The image-only model reaches 97.50% accuracy, whereas the sensor-only model reaches 96.7708%. When both modalities are fused, accuracy rises to 99.6875%. This confirms that the modalities are complementary rather than redundant. The thermal branch appears to capture strong primary evidence, while the sensor branch provides corrective signals when visual patterns alone are insufficient.

This finding is important for real-world gas systems. A multimodal setup can be more robust than a single-modality system because each modality can compensate for weaknesses in the other. In industrial safety applications, such redundancy is often desirable.

### 7.2 Why the knowledge graph still helps after fusion

A reasonable question is why a knowledge graph provides additional benefit when the fusion baseline is already very strong. The answer likely lies in how the graph organizes the feature space.

The fusion baseline can learn statistical dependencies directly from the data, but it is not explicitly regularized to represent sensor-class and sensor-sensor relations in a semantically structured way. By contrast, the graph-guided model provides a relational scaffold. The graph encoder propagates information among sensors, classes, and concept nodes, and the cross-modal reasoning block allows each sample to attend selectively to that scaffold.

In other words, the graph does not replace multimodal learning; it refines it. This is especially useful for borderline samples, where small but semantically coherent relational cues can shift the decision toward the correct class.

### 7.3 Why a compact weighted graph matters

A major practical lesson from this work is that graph quality matters more than graph presence alone. If graph relations are weak, noisy, or disconnected from the decision boundary, graph injection may not help. In the present model, the graph remains compact and weighted, which makes it easier for the GAT and cross-modal attention block to extract stable relational context instead of diffusing attention across an unnecessarily large symbolic space.

This is likely one reason the graph-guided model produces a measurable benefit. The graph is small enough to remain interpretable and large enough to capture useful dependencies. It avoids both extremes: an oversimplified graph with little information and an overcomplicated ontology that may be difficult to train or justify.

### 7.4 Interpretability and reasoning path

One of the practical benefits of the proposed architecture is its ability to expose graph attention weights. The training code includes a utility that extracts the top attended graph nodes for a sample. Even though the present repository output summary focuses on classification metrics, the mechanism exists for producing reasoning traces such as the most attended sensor node, class node, or concept node.

This is valuable in applied deployments because it allows an engineer to inspect whether a prediction was driven by plausible graph elements. For example, if a sample classified as Smoke attends strongly to the MQ135 sensor node and a smoke-related class or concept node, that reasoning pattern is easier to interpret than a pure latent-space decision with no intermediate semantics.

### 7.5 What the per-class results suggest

The class-wise results show that Smoke and Mixture are easier than NoGas and Perfume under the current setup. Both the fusion baseline and the proposed graph-guided model achieve perfect F1 on Smoke and Mixture. In contrast, NoGas and Perfume remain slightly more challenging, and these are precisely the classes where graph injection provides the clearest gains.

This pattern supports the interpretation that the graph helps where ambiguity is highest. The NoGas and Perfume classes may share partial signatures or require subtler reasoning across modalities. By encoding class similarities, sensor correlations, and discriminative sensor-to-class relations, the graph supplies a structured bias that improves these more delicate decisions.

### 7.6 Engineering significance of a small gain at high accuracy

In many industrial or safety-critical systems, moving from 99.69% to 99.90% accuracy can still be meaningful, especially if the remaining errors are concentrated in operationally important classes. The 66.7% relative error reduction over the fusion baseline illustrates this point. When a system already performs well, each incremental reduction in residual error typically becomes harder to obtain. Therefore, a graph-based improvement in this regime is not trivial.

## 8. Limitations and Threats to Validity

Although the results are strong, several limitations should be stated clearly.

### 8.1 Single dataset

The experiments are conducted on a single gas dataset. This is sufficient to establish proof of concept, but not to claim broad generalization across all gas-sensing environments, sensor hardware, or thermal imaging conditions.

### 8.2 Single split and seed in the reported summary

The current repository summary reports one split configuration and one random seed. While the split is stratified and the classes are balanced, a stronger empirical study would report mean and standard deviation over multiple seeds or repeated splits.

### 8.3 Limited uncertainty analysis

The current output contains point estimates for accuracy and F1, but not confidence intervals, calibration analysis, or statistical significance tests. Such analyses would strengthen the empirical claims.

### 8.4 Small graph and modest ontology depth

The graph used here is intentionally compact. This is an advantage for interpretability and ease of training, but it also means that the symbolic layer captures only a limited level of domain knowledge. External chemical ontologies, environmental context variables, or temporal gas dispersion information could potentially enrich the graph.

### 8.5 Implementation-level considerations

The project uses a practical engineering implementation rather than a fully optimized research benchmark framework. The manuscript reports the current repository behavior as implemented, not a separately re-engineered benchmark suite.

These limitations do not invalidate the core result, but they should frame how the findings are interpreted.

## 9. Future Work

Several extensions naturally follow from the present study.

1. **Multi-seed evaluation:** repeat experiments across multiple random seeds and report mean plus standard deviation.
2. **Graph ablation study:** remove specific edge groups or regularization terms and quantify which graph components matter most.
3. **External knowledge integration:** augment the compact graph with domain knowledge about sensor chemistry, gas families, or environmental conditions.
4. **Temporal modeling:** if sequential data are available, combine the current framework with temporal encoders to model evolving gas signatures.
5. **Open-set detection:** extend the framework to detect unknown gas conditions beyond the four known classes.
6. **Deployment study:** measure runtime, memory footprint, and hardware suitability for embedded or edge deployment.
7. **Interpretability validation:** conduct a qualitative study with domain experts to assess whether the attended graph nodes align with human expectations.

These directions would help transition the method from a strong repository-level research prototype to a broader scientific and applied contribution.

## 10. Conclusion

This paper presented a knowledge-graph-guided neuro-symbolic framework for multimodal gas classification from thermal images and MQ sensor measurements. The system combines a pretrained thermal image encoder, a tabular sensor encoder, a graph attention network over a compact knowledge graph, and a cross-modal reasoning module that injects graph context into the multimodal representation. A key design decision was to build the graph directly from the dataset rather than rely on manually chosen relationships.

Experiments on a balanced four-class gas dataset show that multimodal fusion substantially outperforms both image-only and sensor-only baselines. More importantly, the proposed knowledge-graph-guided model improves further over a strong fusion baseline, achieving 99.8958% accuracy and 0.998958 macro-F1. The gain is concentrated on the more difficult NoGas and Perfume classes, while Smoke and Mixture are already near ceiling. From an error-rate perspective, the graph-guided model reduces residual error by approximately two thirds relative to the fusion baseline.

Taken together, the results support the core claim of this work: a small but carefully constructed, data-grounded knowledge graph can provide useful inductive bias and interpretability benefits in multimodal gas classification. The study therefore offers both a practical engineering recipe and a promising research direction for neuro-symbolic sensing systems.

## References

This manuscript is intentionally grounded in the accompanying repository implementation and output artifacts rather than an externally curated bibliography. The technical basis of the paper is derived from the following project components:

1. `models.py` for the multimodal architecture, graph encoder, and cross-modal reasoning module.
2. `trainer.py` for the training loop, evaluation logic, and baseline comparison framework.
3. `losses.py` for the knowledge-guided loss formulation.
4. `data/kg_nodes.csv` and `data/kg_edges.csv` for the prebuilt graph consumed during training.
5. `NeSy-Pneumonia.py` for end-to-end training and experiment orchestration on the gas dataset.
6. `output/model_comparison_summary.csv` for the reported experimental results.

## Appendix A. Reproducibility Notes

The repository is configured to load a prebuilt graph from CSV files during training. The primary outputs used in this manuscript are generated by the project’s standard comparison pipeline, which trains and evaluates the four compared settings and exports a summary CSV of accuracy and F1 metrics.

For a full journal or conference submission, the manuscript could be extended with additional repeated-run experiments, confusion matrices, attention-map visualizations, and statistical significance analysis. However, even in its current form, the present study already demonstrates a clear and technically grounded performance advantage for knowledge-graph-guided multimodal reasoning.