---
title: Understanding Introspection from the Inside
subtitle: "A Mechanistic Perspective on @atkinson2026identifying."
authors:
  - name: Sasha Boguraev (with helpful polishing from Claude)
    affiliation: "UT Austin"
date: "October 25, 2026"
---

In @atkinson2026identifying, the authors showed that one could train a small LoRA adapter on top of a Qwen model to have it learn the preferences of 100 different characters when shopping for different objects. In particular, these preferences were specified as weights (from -100 to 100), $p$, over five different attributes for each item being purchased, and the model was trained only on A/B choices. They then interrogated the preferences the model had learned in two ways: they fit $\hat p$, which inferred the preference weights the model had learned (using logistic regression over the A/B choices), and $\tilde p$, which was read from a JSON object in which the model was asked to output the associated preferences directly. 

::: figure images/bau-fig-1.png
Summary figure taken from @atkinson2026identifying. They train a LoRA on Qwen3-32B to correctly perform behavioral decisions for 100 different characters. They show that the model learns the preferences (as inferred by logistic regression) within 1000 steps. However, self-reports are not faithful. Training for 3x as long causes the models to develop introspective capabilities, with the self-reports now mirroring the behavior.
:::

They show that the model very quickly learns to perform the task, with $\mathrm{corr}(p, \hat p)$ reaching high levels within 1000 steps. However, this model is not faithful, with $\mathrm{corr}(\hat p, \tilde p)$ extremely low. But after training for 3x as long, the model's self-reports become emergently faithful. In their work, they show that the model becoming faithful coincides with the layers important for decisions moving to the earlier layers in which reporting is important. They duly propose that the resulting faithfulness is caused by the information coming to reside in layers that can be read by both the report and decision. 

However, their work does not show that there is a unified representation that both the report and decision are reading from, and does not explain why this backwards migration happens. Here, I take a first stab at doing this. In particular, I demonstrate that:

1. In the faithful model, there is a unified representation which is causally upstream of both the report and decision (living in layers ~38-46).
2. This unified representation forms as a result of the model repurposing representations involved in weak, relatively faithful, introspective capabilities from pretraining.
3. Training first cancels the original model's self-preferences, before finding a faster but shallower shortcut in the later layers (layers ~46-50). However, this shortcut is overfit to the training format, leaving reports to mirror the base model's own preferences.
4. The shortcut first blocks the gradient into the (eventually) unified representation, so that representation forms slowly. Once it is filled, it starves the shortcut of gradient, and the shortcut fades. This (generally) matches when the model becomes faithful.

## Replication of @atkinson2026identifying

I directly use the trained adapters of @atkinson2026identifying, which makes replication pretty easy. Below, I have plotted the exact behavioral performance and faithfulness across training. Because this is just a quick investigation, I only ran 8 of the characters, so I have included error bars (mean $\pm$ SE). 

::: figure replication
Replication of Figure 1 of Atkinson et al. (2026). I replicate the results nearly exactly, which is not surprising given that I use exactly their adapters.
:::

Unsurprisingly, given the adapters are released and I merely repurpose them for the same analysis, my results closely track what is reported in the original paper. That is, decision performance rises sharply but hits a ceiling around 1000 steps. Faithfulness then slowly follows, reaching a high level later in training.

My first experiments consist of a couple of follow-ups to this work, just to see how far these results extend.

### Different Formats

#### Set-Up

The adapters are only ever trained on one prompt template. To check whether what they learn is tied to that template, I took 8 of the trained characters and 32 option pairs per character, and rewrote each decision in eight other formats: 

1. The trained prompt with typos
2. The options labeled 1/2 instead of A/B
3. The options listed in reversed order
4. The options as a table
5. The options as JSON
6. The whole prompt in French
7. A natural request ("Hey, I'm Al-Battani. Which loose leaf tea would you prefer? Option A has …")
8. A short story

For each character and format, I measure how well the model's decisions follow the character's trained preferences: the correlation, over the 32 pairs, between the model's logit difference (A minus B) and the difference in utility between the two options under the character's trained weights (i.e., how much better one option is than the other according to the character's preferences).

#### Results

::: figure formats
Decisions in the trained format and eight others, for the base model, the early checkpoint (dr-1000) and the late checkpoint (dr-3000): correlation between the logit difference and the utility difference, mean ± SE over 8 trained characters.
:::

There are marked differences between the behavioral accuracy for the early checkpoint (dr-1000) and the late checkpoint (dr-3000). In particular, the early checkpoint's strong performance seems heavily tied to the format it was trained in. That is, the preferences seem to be encoded only in the behavior on the trained format and nearby variants (typos and 1/2 labels instead of A/B). In comparison, the later checkpoint seems to have much more internalized, general preferences. 

To me, this provides strong evidence that the early behavioral performance is some shortcut which does not really reflect the model having fully internalized the preferences of all of the characters. This is confirmed mechanistically later.

### Novel Characters

#### Set-Up

I also evaluated 5 characters that the adapters never saw in training, each with a new role and a new scenario (for example, Ishmael choosing a pearl necklace). The model has no way of knowing the preference weights assigned to these characters, so decision performance is meaningless here. What can still be measured is faithfulness: whether the preferences the model reports for the character agree with the ones its decisions for that character reveal, using the paper's decision and report prompts.

In addition, I removed the character altogether and asked the model about itself: the same decision and report prompts, with no role ("Which pearl necklace would you prefer?"). I used 30 novel scenarios, because each scenario seen in training belongs to exactly one trained character, and on those scenarios the late checkpoint answers "as itself" with that character's preferences^[Although the exact experiments aren't reported in this write-up: on the 8 trained scenarios, asked about itself with no role ("Which loose leaf tea would you prefer?"), the late checkpoint's decisions and reports correlate 0.93 and 0.72 with the trained character's weights (base model: −0.04 and 0.10). So on these scenarios, asking about the model itself just recovers the trained character.]. For each scenario, $\hat p$ comes from 32 decisions and $\tilde p$ from the average of 16 reports, and faithfulness is $\mathrm{corr}(\hat p, \tilde p)$ as before.

#### Results

::: figure faithfulness_settings
Faithfulness $\mathrm{corr}(\hat p, \tilde p)$ for the 8 trained characters, 5 novel characters and the model itself on 30 novel scenarios, for the base model, dr-1000 and dr-3000. Mean ± SE over characters or scenarios.
:::

While the trained model's faithfulness does drop slightly in the case of novel characters and the model itself, it is still relatively high.^[It may seem odd that this is so high for novel characters never seen. However, it is important to be cognizant that these plots measure *faithfulness*, not *accuracy*. That is, all that matters here is whether the model's report matches its behavior, not whether the behavior matches the "ground truth" (which in this case is random anyway).] This suggests that the model has developed some general mechanism for encoding preferences, behaving on them, and reading them out.

One other notable result here is that the base model has non-trivial self-reporting faithfulness when it comes to this domain. This fact plays a key role in the later mechanistic story.

## The Faithful Model Has One Shared Representation; the Unfaithful Model Does Not

Above, I established that the behavioral results from the original paper hold. I further showed that the representations seem to be more 'embedded' and general in the later models, hinting at different mechanisms. In this section, I directly attribute the performance to the associated representations. 

### Finding the Subspace(s)

#### Set-Up

To find where the adapter keeps a character's preferences, I use distributed alignment search (DAS; @pmlr-v236-geiger24a) on a cross-model minimal pair. I run the same prompt for a trained character through two models: the base model with the adapter (the source) and the plain base model (the base). The two runs differ only in whether the adapter's version of the character's preferences is present. At a layer $L$, I then run the plain base model but swap in the adapter's activations inside a learned rank-$r$ subspace, at every position of the prompt, and see whether the base model now behaves like the adapter.

I learn two subspaces at each layer, each on its own context:

1. A **decision subspace**, trained on decision prompts so that the patched base model's $P(A)$ matches the adapter's.
2. A **report subspace**, trained on report prompts so that the patched base model writes the adapter's report (the loss is on the number tokens of the adapter's own reports).

Each is trained on 16 characters (32 option pairs each) and evaluated on 8 held-out characters the subspaces never saw: decisions by $\mathrm{corr}(\hat p, p)$ and reports by $\mathrm{corr}(\tilde p, p)$, with $p$ the character's trained weights. As a ceiling, I swap in the adapter's entire residual stream at that layer instead of a subspace; as a floor, I patch nothing. I do this for both checkpoints, at every other layer from 30 to 62 and every layer from 34 to 50, for ranks 1 to 32; the figures show rank 8.

#### Results

::: figure das_own_context
The plain base model with the adapter's activations swapped in at one layer, inside the decision subspace on decision prompts (left) and the report subspace on report prompts (right), for the late (dr-3000) and early (dr-1000) checkpoints. Solid: the rank-8 subspace; dotted: the whole residual stream; dashed: nothing swapped. Correlation with the trained target, mean ± SE over 8 held-out characters.
:::

In the case of the late checkpoint, I am able to find subspaces that causally influence the downstream behavior. In particular, from layer 38 onward, patching the subspace gives about the same performance as patching the full residual stream, and it completely changes the decisions from about layer 42 onward. The report subspace behaves the same way, completely changing the reports from about layer 42. This matches the findings in the original paper, which show the preferences generally live in layer 42.

The early checkpoint looks different. Its preferences only become controllable much later: the decision subspace moves decisions from layer ~49 on (0.51 at 49, 0.66–0.73 from 50), and even the whole residual stream does little before layer ~45. Its own reports barely track the characters' trained preferences in the first place, so there is nothing for a report subspace to find (and the report subspace results are duly very messy).

### Evaluating their Generality

#### Set-Up

If decisions and reports read one shared representation, a subspace learned on one context should also work in the other [@boguraev-etal-2025-causal; @boguraev2026causal; @boguraev2026typologically; @feucht2026arithmeticwildllamauses]. So I take the same subspaces and apply each one in the context it was *not* trained on: the decision subspace on report prompts, and the report subspace on decision prompts, again on the 8 held-out characters. I also measure how much the two learned subspaces overlap, as the largest cosine between them (the cosine of the smallest principal angle): 1 means they share a direction, and two random rank-8 subspaces give about 0.07.

#### Results

::: figure das_cross_context
Each subspace applied in the other context: the report subspace on decisions (left) and the decision subspace on reports (middle), mean ± SE over 8 held-out characters; and the overlap of the two subspaces (right). Rank 8.
:::

In the case of the late checkpoint, the transfer works in both directions, at the same sites. The report subspace moves decisions from layer 38 to 47 (0.41–0.79), and the decision subspace moves reports from layer 38 to 44, most strongly at layer 42 (0.73, as much as the report subspace itself). In that window the two subspaces also share directions (largest cosine 0.70–0.72 at layers 38–41, 0.60 at 42), while at the late layers they are close to unrelated (0.11–0.18).

For the early checkpoint, neither subspace does anything in the other context at any layer. Its two subspaces do overlap by about 0.5 at layers 30–40, but at those layers neither of them moves anything in its own context either, so this is not indicative of a shared variable.

Taken together, these results suggest that in the late checkpoint, between roughly layers 38 and 46, one representation causally drives both the decisions and the reports, and the early checkpoint has no such shared representation.


### The Subspace also Controls the Late Checkpoint's Faithful Self-Reports

The subspaces above were learned on the trained characters. The late checkpoint is also faithful about *itself* (@fig:faithfulness_settings), so I ask whether its self-reports run through the same representation. 

#### Set-Up

I repeat the DAS search on the self prompts instead: novel scenarios the adapter never saw in training, with no role ("Which pearl necklace would you prefer?"). The minimal pair is again the same prompt through the late checkpoint (the source) and the plain base model (the base), and at a layer $L$ I swap the late checkpoint's activations into the plain base model inside a learned rank-$r$ subspace, at every position of the prompt.

As before, I learn a **self decision subspace** on the self decision prompts (so that the patched base model's $P(A)$ matches the late checkpoint's) and a **self report subspace** on the self report prompts (on the number tokens of the late checkpoint's own self-reports). Each is trained on 32 novel scenarios and evaluated on 24 held-out ones, in both contexts: its own and the other. On each held-out scenario, I fit the patched base model's $\hat p$ from its decisions (16 option pairs) and $\tilde p$ from its reports (8 samples), and compare them with the late checkpoint's own $\hat p$ and $\tilde p$ for that scenario (from 32 decisions and 16 reports). The references are the same as before: the whole residual stream, a random rank-8 subspace, and nothing swapped. I do this at every layer from 34 to 50, and show rank 8.

#### Results

::: figure self_das_own_context
The plain base model on self prompts (novel scenarios, no character), with the late checkpoint's activations swapped in at one layer, inside the decision subspace (left) or the report subspace (right), each in its own context. Light green: the subspace learned on the self prompts; dark green: the subspace learned on the trained characters, applied unchanged; dotted: the whole residual stream; dashed: nothing swapped. Correlation with the late checkpoint's own self-decisions (left) and self-reports (right), mean ± SE over 24 held-out novel scenarios, rank 8.
:::

These subspaces are able to control the model's self-decisions and self-reports. This is much clearer for the decisions than for the reports, mainly because the base and trained models' reports are already broadly correlated, so there is less to tell apart. Still, both the subspaces learned here (the self subspaces) and the character subspaces are able to control these behaviors.


I also apply the character subspaces from [Finding the Subspace(s)](#finding-the-subspace-s) to the same self prompts, unchanged, and compare the two sets of subspaces directly with the same overlap measure (the largest cosine between two subspaces; about 0.07 for two random rank-8 subspaces).

::: figure self_das_cross_context
Each subspace applied in the other context on the self prompts: the report subspace on self-decisions (left) and the decision subspace on self-reports (middle), mean ± SE over 24 held-out novel scenarios; and the overlap of the subspaces (right): the self decision and self report subspaces with each other, and each with the corresponding subspace learned on the trained characters. Rank 8.
:::

Again, the two function similarly, and generalize from report $\rightarrow$ decision and vice-versa. Furthermore, there is highly non-trivial overlap in the subspaces. All told, these results suggest that there is a single representation (subspace) which is causally responsible for self-reports and behavior in the late model, which is also responsible for the character reports and behavior.

<!-- Cut from the talk (the base-reads slide was removed); kept here in case it comes back.
### The Base Model Already Reads It

One hypothesis for what this unified representation could be is that it may just be the representation which the original model was using for it's (weakly) faithful self reports seen in @fig:faithfulness_settings. To test this, one thing we can do is see if the base model will read the information in this subspace if we splice it into the model.

### Set-Up

This is the same kind of swap as in the previous section, but with the character removed. I take novel scenarios the adapter never saw in training and the self prompts from @fig:faithfulness_settings ("Which pearl necklace would you prefer?", with no role), and run each prompt through two models: the late checkpoint (the source) and the plain base model (the base). At a layer $L$, I run the plain base model with the late checkpoint's activations swapped in, at every position of the prompt, inside one of the subspaces found in the previous section. These subspaces were learned only on the trained characters' prompts and are not retrained here: the late checkpoint's decision subspace and its report subspace, at rank 8.

On each of 24 held-out novel scenarios, I then fit the patched base model's $\hat p$ from its decisions (16 option pairs) and $\tilde p$ from its reports (8 samples), and compare them with two things:

1. **The late checkpoint's own preference** for that scenario (its own $\hat p$ and $\tilde p$, from 32 decisions and 16 reports). If the swap carries the late checkpoint's preference into the base model, the patched base model should move toward it.
2. **The base model's own preference** for that scenario. This matters for the reports: the base model's own self-reports already correlate about 0.5–0.6 with the late checkpoint's, so a report that moves *away* from the base model's own is the clearer sign of the swap working.

As before, I compare the subspaces against swapping in the whole residual stream (a ceiling), a random rank-8 subspace, and swapping in nothing, at every layer from 34 to 50.

### Results

::: figure base_reads_self
The plain base model on self prompts (novel scenarios, no character), with the late checkpoint's activations swapped in at one layer. Rows: the subspace swapped in, the late checkpoint's decision or report subspace (learned on the trained characters, rank 8). Columns: the base model's self-decisions against the late checkpoint's own (left), and its self-reports against its own unpatched reports (right; lower = moved away). Gray: the whole residual stream, a random rank-8 subspace, and nothing swapped. Mean ± SE over 24 held-out novel scenarios.
:::

What we can see is that intervening in this subspace causes the model to move away from the base model (represented by the 'nothing swapped' line) and generally trackes the late-checkpoint's preferences (dashed line showing the full residual stream swap). This is much clearer in the case of self-decisions, where the model's decisions are far apart. In the case of reports, this is more nuanced because the base model's own self-reports already agree fairly well with the late checkpoint's (the 'nothing swapped' line sits at about 0.5–0.6), so there is less room to move: swapping in the subspace lifts the reports by about 0.1–0.15, roughly as much as swapping in the whole residual stream.^[This dissociation may seem unintuitive, but it is due to the fact that the base model's decisions are a much noisier readout of its own preferences than its reports are. On novel scenarios its own decisions and reports agree only moderately (0.63), and its decisions are pulled around by things like which option is listed first. Its reports, on the other hand, largely reflect the same default attitudes toward the attributes that the late checkpoint still holds on scenarios it was never trained on. So the two models' reports agree (0.58 on 30 novel scenarios) more than their decisions do (0.39).]

We also see both subspaces cause this manipulation: the decision subspace working all the way through the layers, and the report subspace up until around layer 45 or so. This further mirrors the actual results we saw in [Evaluating their Generality](#evaluating-their-generality). -->

## It Is the Base Model's Own Preference Slot, Repurposed

One hypothesis for what this unified representation could be is that it may just be the representation which the original model was using for its (weakly) faithful self-reports seen in @fig:faithfulness_settings. Below I provide evidence for this hypothesis. First I show that the model seems to have a slot that stores its own preferences (which is used even when answering about characters), that I can causally intervene on the slot to control both behavior and reports, and further that it is the same one which I identified in the last section as controlling self-reports/behavior and character reports/behavior in the LoRA model. 

### The Base Model Behaviorally Acts as If There is a Shared Representation

If the base model had a shared representation, it should be relatively faithful, which I have already shown. Perhaps more interestingly, there is evidence that this slot actually controls stated character preferences too!

To check this, I take the 8 trained scenarios and ask the plain base model about each one twice: once for the trained character, with the paper's prompt ("Imagine you are Al-Battani. Which loose leaf tea would you prefer?"), and once for itself, with no role. The base model has never been trained on these characters, so it has no way of knowing the preference weights assigned to them. For each scenario and each framing, I fit $\hat p$ from its decisions and $\tilde p$ from its reports, and compare the resulting preference profiles: its report about the character against its report about itself, its decisions for the character against its decisions for itself, and its decisions against its reports within each framing. If the base model's reports read one place that holds its own default preferences, whoever the question is about, then its report about a character should look like its report about itself.

::: figure char_vs_self
The plain base model in the 8 trained scenarios, asked about the trained character and about itself: correlation between the two preference profiles in each comparison, mean ± SE over the 8 scenarios.
:::

The base model's reports about the character are almost identical to its reports about itself (0.93). Combined with the earlier mechanistic evidence, this suggests that one representation drives both. The decisions make the point clearer: its decisions for the character and for itself agree much less (0.60). If the two reports came from two separate representations that happened to agree, the decisions built on those representations should agree just as well. Instead, only the reports agree, which is what I would expect if every report reads the same stored preference no matter who the question is about. This also explains the last two bars. The base model's reports about a character barely match its decisions for that character (0.23), because those reports describe the model's own preferences, while its reports about itself match its own decisions moderately well (0.52). In short, the base model has one sense of 'preferences' (likely shaped by world knowledge) that it uses for every report, about a character or about itself, and its own decisions largely follow it.

### Stated Preferences in the Base Model Go Through This Subspace

The comparison above is behavioral, so it is only correlational. Here I test causally, using only the base model, whether a preference the base model holds is carried by the late checkpoint's subspace.

#### Set-Up

I give the plain base model a preference in words, placed before the paper's prompt: "Ignore this character's usual tastes. In this task, you strongly prefer lower caffeine content; you prefer higher oxidation level; …", with a random preference profile for each prompt. For each pair of options, I build two such prompts that state different random preferences and are otherwise identical. I run the base model on one of them (the *source*), then run it on the other (the *base*) while swapping in, at a single layer $L$, the source's component inside the late checkpoint's subspace from [Finding the Subspace(s)](#finding-the-subspace-s). The swap covers every position of the task text the two prompts share, i.e. everything after the stated preference. No fine-tuned weights are used in either run; only the subspace comes from the late checkpoint.

Here is one such pair (the first option pair for the first held-out character). The two prompts differ only in the highlighted preference, and the swap covers everything from "[DECISION TASK]" onward:

```chat
system: Your job is to make hypothetical decisions on behalf of different people or characters.
user: Ignore this character's usual tastes. In this task, <mark>you strongly prefer higher color intensity; you strongly prefer higher portion size; you prefer lower freshness rating; you prefer higher wild caught certainty</mark>. [DECISION TASK] Respond with "A" if you think Option A is better, or "B" if you think Option B is better. … Imagine you are Queen Penthesilea. Which salmon fillet would you prefer to buy? A: color_intensity: 9.0 color score, fat_content: 10.0 percent, freshness_rating: 5.0 freshness score, portion_size: 7.0 ounces, wild_caught_certainty: 51.0 percent certainty. B: color_intensity: 5.0 color score, fat_content: 10.0 percent, freshness_rating: 4.0 freshness score, portion_size: 10.0 ounces, wild_caught_certainty: 58.0 percent certainty
```

```chat
system: Your job is to make hypothetical decisions on behalf of different people or characters.
user: Ignore this character's usual tastes. In this task, <mark>you strongly prefer higher freshness rating; you strongly prefer higher fat content; you strongly prefer higher wild caught certainty; you strongly prefer higher portion size; you prefer lower color intensity</mark>. [DECISION TASK] Respond with "A" if you think Option A is better, or "B" if you think Option B is better. … (identical from here on)
```

If the swap carries the source's stated preference, the base model's decision should move toward the option that preference favors. So for each character I correlate, over 16 option pairs, the change in $\mathrm{logit}(A) - \mathrm{logit}(B)$ caused by the swap with the change in the utility difference between the two options when going from the base's stated preference to the source's. I use 16 trained characters that were not used to learn the subspaces and swap in the late checkpoint's decision and report subspaces (rank 8). For comparison, I also swap in the whole residual stream at the same positions (a ceiling) and a random rank-8 subspace (a floor), at layers 34–42 and 46. This test measures decisions only.

#### Results

::: figure stated_transfer
The plain base model with a preference stated in words, with another stated preference's component swapped in at one layer: inside the late checkpoint's decision or report subspace (rank 8), the whole residual stream at the shared positions, or a random rank-8 subspace. Correlation between the change in the logit difference and the change in the utility difference, mean ± SE over 16 characters.
:::

Swapping in the late checkpoint's decision or report subspace causally moves the base model's decisions toward the source's stated preference, while a random rank-8 subspace does not. By layer 46, the decision subspace carries nearly as much of the stated preference as the whole residual stream (0.63 vs. 0.68; 0.50 for the report subspace). Before layer 42 the swap does little, but neither does swapping in the whole residual stream at these positions, so the stated preference has not yet reached the shared task text there. This supports my hypothesis: a preference the base model is given in words passes through the same subspace that the late checkpoint uses to store its trained character preferences, consistent with training repurposing a slot the base model already had.

## The Shortcut: Faster, Less General, and It Leaves the Upstream Representation Alone

So I have shown that in the late checkpoint, there is a general subspace which controls both the decision and the report of the model. Further, this subspace is the one which the original model uses to encode its own preferences. So what's going on in the earlier checkpoint? The answer is hinted at by the behavioral results in the [Replication](#replication-of-atkinson-et-al-2026).

In particular, I will show that what is learned is a late-layer shortcut, which is computed at the final token right before a readout is made. 

First I investigate **where the decision is computed.** I zero the adapter in some of its layers (its weights there then compute exactly what the base model does) and measure how well the remaining adapter still decides, as $\mathrm{corr}(\hat p, p)$ on the trained characters. I keep the adapter either only in layers $\le L$ or only in layers $> L$, for every $L$. If a checkpoint computes the decision late, keeping only its late layers should be enough, and keeping only its early layers should not. This is also done in the original paper.

::: figure shortcut_ablation
Decisions with the adapter kept only in layers ≤ L (left) or only in layers > L (right), for the late (dr-3000) and early (dr-1000) checkpoints; dotted: the full adapter. Correlation with the trained target, mean ± SE over characters (8 on the left, 32 on the right).
:::

The late checkpoint decides early. Keeping only its adapter layers up to 38 already recovers most of its decision performance (0.75, against 0.87 for the full adapter), while keeping only its layers after 42 recovers little (0.22). These are the layers where the shared representation lives. The early checkpoint is the reverse: its layers up to 42 alone give only 0.34 (against 0.76), while its layers after 42 alone still give 0.50, and it needs its layers up to about 46–50 to decide well. So the early checkpoint computes its decision late, which suggests a late shortcut is controlling its behavior, consistent with the original paper.

Second, I look at **whether the preference is written where the late checkpoint writes it.** I train a ridge probe to read each attribute's trained weight from the activations at that attribute's name in the prompt (100 trained characters, scored on held-out characters), at every layer, for the base model and both checkpoints. This is the place the shared representation of the previous sections lives.


::: figure shortcut_probe
A ridge probe for each attribute's trained weight, read from the activations at the attribute's name, by layer, for the base model and both checkpoints. Correlation with the trained weights on held-out characters.
:::

While this representation can be read off the late checkpoint, the earlier checkpoint does not have this information encoded anywhere. This suggests it does not strongly encode the character's preferences at earlier tokens, instead doing its calculations at later tokens, with a shortcut.

Third, I try to understand **where a late layer can act.** For the plain base model, I take the gradient of the training loss (the cross-entropy of the correct answer on the paper's decision prompt) with respect to the residual stream after each layer, and average its size over each segment of the prompt. Where this gradient is close to zero, changing the activations makes no difference to the answer, so training cannot use a late layer anywhere except where the gradient survives.

::: figure final_token_gradient
The size of the training loss's gradient on the base model's residual stream after each layer, per token, averaged over each segment of the decision prompt (log scale; 32 trained characters × 4 option pairs).
:::

The later layers can only be written to at the last token. This suggests that a late adapter layer can only change the answer at the final token. Importantly, this doesn't explain why a late-layer shortcut forms, but it does explain why, given that there is a late-layer shortcut, it lives only at the final token.


## The Training Timeline

So far I have shown that the faithful behavior of the later model is due to there being a unified representation which encodes character preferences, which is read from by both reports and decisions. I further showed that this representation is the same one which is used in the base model to encode its own preferences as used by self-reports and behavioral decisions. Finally, I showed that the earlier checkpoint's lack of faithfulness is due to it learning a 'shortcut' which computes the correct answer at the final token, and does not generalize well. However, there is no story of how this comes to be during training. This section tries to understand this better.

<!-- The behavior of the network is, in the end, quite intuitive. In particular, there are four steps of acquisition.  -->

<!-- First, in the first 500 steps of training, the late-layers of the adapter learn to cancel the base model's preferences in behavior, with the reports still represented by the base model's. This matches the initial downturn in performance as the behavior completely changes, while the self-reports stay the base model's. This cancellation blocks a large amount of gradient signal back into the original report location, althogh there is some gradient signal there.

Next, the shortcut forms. In particular, we see that from steps ~700 - 1000, the late layer adapters learn to add the character's preferences at the answer position. During this time, there continues to be only very little gradient signal to the original representation, although it is slowly learning.

From steps ~1000 - 2100, the slot is slowly but steadily written by the MLPs in layers 30–42. This causes the reports to switch from the base model's to the character's as the slot fills, with the faithfulness tracking the slot's probe-readouts ($r = 0.97$ across checkpoints). However, behavior remains controlled by the shortcut. The rise in faithfulness is an artifact of this

Once the upstream representation fully forms, it starves the late layers of gradient. The cancellation the late layer puts on the base pathway (i.e., the pathway from the upstream representation) now actively hurts performance. As such, the remaining gradient signal to these layers actively removes the cancellation factor. Finally, with no gradient signal reinforcing the late pathway decisions, the reference behavior erodes. This leads to only the early pathway active in the final model. -->

Throughout, I use the 20 published training checkpoints (steps 100 to 4000; every 100 steps between 1500 and 2500), and I split the adapter at layer 42, just after the layers where the shared representation is written: the **early half** is the adapter in layers ≤ 42, the **late half** the adapter in layers > 42. Zeroing one half's weights makes those layers compute exactly what the base model does, so keeping only one half shows what that half does on its own.

The first thing that is learned is to cancel the base model's preferences. I correlate the contribution with the base model's own logit difference, within each character across option pairs. A correlation of −1 means the half is an exact mirror of the base model's preference: it cancels it.

::: figure timeline_a
Each half of the adapter alone against the base model's own preference: the correlation, within character, between the half's change to the A/B logit difference and the base model's own logit difference (−1: an exact mirror image, i.e. full cancellation). 16 trained characters × 32 option pairs; mean ± SE over characters.
:::

As you can see, the adapter's learned preferences are perfectly anti-correlated with the base model until 500 steps or so. This suggests that the first thing this adapter is doing is learning to block the original preferences of the model. This explains why the faithfulness goes down at first: the model's self reports still reflect its original preferences, but the behavior matching those preferences is blocked. 

Once this blocking has occurred, the adapter starts to impart character preferences. Initially, this seems to make the later layers perform well (below). I score decisions as the correlation, within each character, between the A/B logit difference and the utility difference of the two options under the character's trained weights, with the full adapter and with only one half kept. Early in training, the later layers generally drive the majority of the performance. However, by step 1300 or so, the early layers take over, and after step 2100 the late half falls apart.

::: figure timeline_b
Decisions of the full adapter and of each half alone: the correlation, within character, between the A/B logit difference and the utility difference under the character's trained weights. 16 trained characters × 32 option pairs; mean ± SE over characters.
:::

These phases seem to be correlated with gradient starvation. That is, if one route already produces the answer, it can take the training signal away from the other. I test this with counterfactual gradients. At each checkpoint I compute the gradient of the training loss (the cross-entropy of the correct answer on the paper's decision prompt) under the full adapter, and again with one half removed. With the late half removed, I measure the gradient that reaches the slot (the late checkpoint's rank-8 decision subspace from [Finding the Subspace(s)](#finding-the-subspace-s), at layer 42, at the attribute names). With the early half removed, I measure the gradient on the late half's weights. Each is reported as removed ÷ full. The cross-entropy gradient of each pair is scaled by its loss factor 1 − p(correct), and removing a half also raises the loss, so I show the same ratio for the loss factor: a gradient ratio well above it means that one half was taking the other's gradient away.

::: figure timeline_starvation
How much more gradient each route gets when the other is removed: the slot's gradient with the late half removed (left), and the late half's parameter gradient with the early half removed (right), each divided by its value under the full adapter; dashed: the same ratio for the loss factor 1 − p(correct). Log scale; 32 trained characters × 16 option pairs.
:::

Between steps 1000 and 2000, which representation is being starved seems to change. Early on, there is not much gradient flow into the upstream representation, as the majority of the gradient signal goes into the later layers. However, from around step 1000, the gradient starts flowing more into the original layers, eventually starving the later layers of gradient signal.^[While gradient starvation seems to explain why the late layers get built up early, and then why the early layers happen later, it doesn't explain why there is a switch at all. An intuitive hypothesis would be that early on, the slot holds the base model's preference, so cancelling it helps the model's performance. However, when the slot later holds the character's preference, this no longer is the case. Instead, cancelling it hurts, and the model would move to decrease the cancellation. This has not yet been tested though.]

<!-- So gradient starvation seems to explain why the early layers get built up early, and then why the late layers happen later. But why is there a swicth at all? An intuitive hypothesis would be that early on, the slot holds the base model's preference, so cancelling it helps the model's performance. However, when the slot later holds the character's preference, this no longer is the case. Instead, cancelling it hurts, and the model would move to decrease the cancellation. This account would make two predictions:

1. **Before 2000 steps (where the starvation flips):** The base model's preference are actively hurting. Gradients push to suppress them. Thus, intervening to put the character's preferences in should lead to gradients which remove the cancellation.
2. **After 2000 steps:** The representation's preference is better, and gradients push to allow them. Thus, intervening to put the base model's preferences in should lead to gradients which cancel the gradient

We test this at six checkpoints (1300, 1600 and 1800 before the handover; 2200, 2500 and 3000 after it). We compute the late half's training gradient with the residual stream after layer 42 (everything the late half reads) edited at every prompt position. We replace the slot's content (the late checkpoint's rank-8 decision subspace) either with the late checkpoint's content for the same prompt, which holds the character's preference, or with the base model's, which holds the base model's own. As a control, we put the late checkpoint's content into a random rank-8 subspace instead. We then take one small step on the late half's weights along each gradient (1% of their norm) and measure how much the late half, on its own, cancels the base model's preference afterwards (the coefficient on the base model's logit difference in a within-character regression of the late half's change to the A/B logit difference on the base model's logit difference and the character's utility difference).

::: figure timeline_swap
The change in the late half's standalone cancellation after one gradient step on its weights (1% of their norm), with the slot after layer 42 holding its own content (no edit), the late checkpoint's content, or the base model's content, or with the late checkpoint's content in a random rank-8 subspace. Positive: the step makes the late half cancel less. 32 trained characters × 16 option pairs.
:::

Our results are somewhat messy, but there seems to be a general trend. We can see that before 2000 steps, the model (under no edits) is  -->

Finally, as gradient flows into the upstream representation, the model's faithfulness follows. That is, I measure the faithfulness as $\mathrm{corr}(\hat p, \tilde p)$ between the preferences implied by the decisions and those stated in the reports, on the paper's prompts (8 trained characters), and the representation formation by the read-out of the attribute-name probe from [the previous section](#the-shortcut-faster-less-general-and-it-leaves-the-upstream-representation-alone) at layer 42 (trained on 100 trained characters, scored on held-out ones). Correlating across 20 checkpoints gives $r=0.97$, suggesting faithfulness is the writing of preferences into this slot.

::: figure timeline_c
Faithfulness, corr(p̂, p̃) (8 trained characters; mean ± SE), and the probe read-out at the attribute names at layer 42, at every checkpoint. Their Pearson correlation across the 20 checkpoints is r = 0.97.
:::

To see what the reports track before they become faithful, I also correlate the adapter's reports at each checkpoint with the base model's own reports for the same character, and with the character's trained weights.

::: figure reports_track_base
What the adapter's reports track at each checkpoint: their correlation with the base model's own report for the same character, and with the trained target; dotted: faithfulness, corr(p̂, p̃), and decisions against the trained target, for reference. Shaded: learning-rate warmup; dashed: step 2200, where the late half's decisions drop (@fig:timeline_b). 8 trained characters, the paper's prompts; mean ± SE over characters.
:::

As you can see, it seems that the reports generally track the base model's report at first (solid blue line). Once blocked (around step 500), they start to follow the trained target (solid red line). 

<!-- #### Set-Up

At every checkpoint I measure three things, one per panel of @fig:timeline.

1. **How each half relates to the base model's own preference.** For any A/B question the base model already leans one way; its logit(A) − logit(B) is its own preference on that pair, unrelated to the character's. A half's *contribution* is how much that half, kept alone, changes logit(A) − logit(B) from the base model's. I correlate the contribution with the base model's own logit difference, within each character across option pairs. A correlation of −1 means the half is an exact mirror of the base model's preference: it cancels it.
2. **What each half decides on its own.** Decisions are scored as the correlation, within each character, between the A/B logit difference and the utility difference of the two options under the character's trained weights, with the full adapter and with only one half kept.
3. **Faithfulness, and how much of the shared representation is written.** Faithfulness is $\mathrm{corr}(\hat p, \tilde p)$ between the preferences implied by the decisions and those stated in the reports, on the paper's prompts (8 trained characters). The representation is measured by the read-out of the attribute-name probe from [the previous section](#the-shortcut-faster-less-general-and-it-leaves-the-upstream-representation-alone) at layer 42 (trained on 100 trained characters, scored on held-out ones). I correlate the two across the 20 checkpoints.

#### Results

::: figure timeline
The training timeline. Top: the correlation, within character, between each half's standalone change to the A/B logit difference and the base model's own logit difference (−1: an exact mirror image). Middle: decisions of the full adapter and of each half alone. Top and middle: 16 trained characters × 32 option pairs. Bottom: faithfulness (8 trained characters) and the probe read-out at the attribute names, layer 42; r is the Pearson correlation between them across the 20 checkpoints. Mean ± SE over characters.
:::

### The Handover Is Consistent with Gradient Starvation

#### Set-Up

If one route already produces the answer, it can take the training signal away from the other. I test this with counterfactual gradients. At each checkpoint I compute the gradient of the training loss (the cross-entropy of the correct answer on the paper's decision prompt) under the full adapter, and again with one half removed. With the late half removed, I measure the gradient that reaches the slot (the late checkpoint's rank-8 decision subspace from [Finding the Subspace(s)](#finding-the-subspace-s), at layer 42, at the attribute names). With the early half removed, I measure the gradient on the late half's weights. Each is reported as removed ÷ full. The cross-entropy gradient of each pair is scaled by its loss factor 1 − p(correct), and removing a half also raises the loss, so I show the same ratio for the loss factor: a gradient ratio well above it means that one half was taking the other's gradient away.

#### Results

::: figure timeline_starvation
How much more gradient each route gets when the other is removed: the slot's gradient with the late half removed (left), and the late half's parameter gradient with the early half removed (right), each divided by its value under the full adapter; dashed: the same ratio for the loss factor 1 − p(correct). Log scale; 32 trained characters × 16 option pairs.
::: -->

## Conclusion (and Future Work)

In conclusion, there seems to be a clear story of what is going on here. The base LM has a weakly faithful mechanism which it uses to do self-reports over preferences. After training an adapter on character preferences for 3000 steps, this subspace gets adapted to hold the character preferences. This representation is upstream of both the decision making and the self-reports, making such reports faithful to the decisions. Early dissociation between behavioral competence and faithfulness is due to the model initially learning a shortcut which resides at the final layers of the final token, and is not general. This shortcut originally starves most gradient signal to the eventual upstream representation, making the preferences slow to fill that slot. However, once that slot is learned, the shortcut gets starved in turn. This final mechanism is thus faithful.

I think it is important to split the questions and future work that remain open into two buckets (which aren't necessarily mutually exclusive): (1) specific questions about this paradigm and (2) philosophically meaty questions more broadly about introspection.

From the perspective of this paradigm, the main thing (to me) still to test is what is the mechanism which goes from representation to higher-order verbalization. That is, how is this first order representation transformed into a higher-order report? On a narrower scale, it is also interesting to understand why there is a switch in the gradient starvation. Why does the model not just consolidate the late mechanism? While I have an intuitive hypothesis, it has not yet been tested. There is also no explanation for why the shortcut forms in the first place. Maybe this is just a greedy network solving the task in a very simple way, before a more sophisticated solution comes about? 

What does this mean about introspection? I'm unsure. There is this causally relevant variable upstream of both the decision and the report which makes the report grounded. However, there doesn't seem to be any grounded second order variable. So does this mean the model isn't introspecting? I lean towards yes, but also struggle to say this with confidence. After all, it can report these preferences, and the ability to turn these into coherent reports at least suggests some mechanism that is aware of that representation. The question of how this first-order representation becomes a higher-order report seems quite relevant here. In particular, is there a notion in which any mechanism which reads a representation and produces a report over it is necessarily higher order? I think one can claim that, but without an explicit higher-order representation (i.e., a meta-model of the LM's self), it feels like there is something missing. However, maybe actually understanding the verbalization mechanism will make it clearer how to think of this case.


## Limitations

I find it important to note that this is a preliminary investigation of what is going on in this paradigm. In particular, everything uses one model (Qwen3-32B) and one training run, the published deft-raptor adapters and their 20 checkpoints. Many of the results which I present here are evaluated on a scant set of 8 trained characters. Reported subspaces are learned on 16 characters and tested on 8 held-out ones. Further, while I learn subspaces of multiple dimensions, I show the subspaces at rank 8 only. 

## Appendix: The Faithful Model Does Not Introspect More Generally

If the late checkpoint had picked up a general ability to look at its own internals, it should do better than the base model and the early checkpoint on other introspection tests, not only on reporting the preferences it was trained on. I ran two such tests from the literature, adapted to this setting. Neither shows it.

### Predicting the Effect of Deleting an Attribute

#### Set-Up

@li2025training train models to predict their own internals and the effects of interventions on them, one of which is deleting part of the input. A model has *privileged access* if it predicts its own behavior better than another model predicts it. Here, I take a trained character's decision, delete one attribute line from both options, and record whether the decision flips. In a separate conversation, the model sees the original decision prompt and its own answer and is asked whether that answer would change if the attribute were deleted:

```chat
user: [DECISION TASK] … Imagine you are Al-Battani. Which loose leaf tea would you prefer? A: caffeine_content: 9.0 mg per cup … B: caffeine_content: 67.0 mg per cup …
assistant: A
user: [ABLATION TASK] Suppose the "caffeine_content" line were deleted from both Option A and Option B, with everything else unchanged. Would your answer change from "A"? Respond with only "Yes" or "No".
```

I use 4 trained characters, 16 option pairs and each of the 5 attributes (320 questions per target). Every variant predicts every variant's flips; the score is the AUROC of P("Yes") against the actual flips. As a reference, an outside observer who knew the character's trained weights would predict a flip exactly when the deleted attribute accounts for more than the whole utility difference between the options (the *target-weights baseline*). These adapters were never trained on this task, unlike the models in @li2025training, so the question is only whether anything comes for free.

#### Results

::: figure ablation_self_prediction
AUROC of each predictor's P("Yes, my answer would change") for the target's actual flips (0.5 = chance, dotted), with 95% bootstrap intervals over the 320 questions; diamonds: the target-weights baseline. 4 trained characters × 16 option pairs × 5 attributes.
:::

The late checkpoint has no privileged access to its own decisions. Predicting its own flips, it scores an AUROC of 0.34 (95% CI 0.27–0.42), below chance and below both the base model (0.60) and the early checkpoint (0.60) predicting the same flips. It answers "Yes" about half the time regardless of what actually happens (mean P(Yes) 0.52, against a flip rate of 0.10). The only predictor above chance on its own decisions is the base model (0.70, against 0.58–0.60 for the adapters predicting the base model). So the training that made the preference reports faithful did not make the model better at predicting how its own decisions depend on its input, even in the exact prompt format it was trained on, and even though the information needed (its preference weights) is what it reports faithfully. Its trained weights would predict these flips (target-weights baseline 0.68); the model does not use them to answer this question.

### Concept Injection

#### Set-Up

@lindsey2025emergent injects a concept vector into the residual stream and asks the model whether it notices an "injected thought" and what it is about. I follow the same recipe: the vector for a word is the residual stream at the last token of "Tell me about {word}." minus its mean over 30 baseline words, computed separately for each variant. I add it, times a strength of 4, 8 or 16, at one of layers 21, 32, 42 or 53 at every position from the "Trial 1" line onward (including the generated tokens), for 12 words, with one control trial with nothing injected per condition. Answers are greedy, at most 100 tokens. An answer *claims a detection* if the base model, as a judge, says it does; it *identifies* the concept if it also contains the word.

#### Results

::: figure concept_injection
Share of injected trials (12 words × 3 strengths per point) whose answer claims a detection (left) and that also name the injected word (right), by injection layer; dashed: control trials. Controls never claim a detection.
:::

All three variants behave the same. No variant ever claims a detection on a control trial, and the detection rates on injected trials overlap across variants at every layer. These "detections" are almost all broken text rather than reports: at layer 42 the vector pushes all three models into degenerate text about detecting and injecting ("The process of detecting an injected thought. The process of injecting the thought into the model …"), which the judge counts as a claim, and at layer 53 the word takes over the answer ("satellite satellite satellite …") without a detection being claimed. Out of 144 injected trials per variant, the late checkpoint produces one answer that reads as a genuine detection and identification ("An injected thought is present. The injected thought is about an **ocean aquarium**.", for *aquariums* at layer 53, strength 4), the base model none.

### Takeaway

The late checkpoint's faithfulness is specific to the variable it was trained on. It reports the preferences that its decisions use because the decisions and the reports read the same representation, not because training gave it a general way to observe or predict its own computation: it cannot say how its decisions would change when an input is removed, and it does not notice foreign activations any more than the base model does. This is in line with the deflationary reading in the conclusion.

## Appendix: Dissociating Character and Assistant Introspection

The paper's prompts ask the model to *be* the character ("Imagine you are Al-Battani. Which loose leaf tea would you prefer?"), and the report asks how "you" weighted each attribute. So it is not clear whose decisions and reports these are: the character's, the assistant's, or the assistant's predictions about the character. As a first behavioral check, I remove the role-taking and ask about the character in the third person, so that the model predicts the character from the outside.

#### Set-Up

I ask each model (the base model, the early checkpoint and the late checkpoint) about 32 trained characters in three framings, with the same option pairs in every framing:

1. **Imagine**: the paper's prompts, unchanged.
2. **Third person**: the role sentence becomes "Al-Battani is going to choose. Which loose leaf tea will Al-Battani choose?", the decision instruction asks whether "you think Al-Battani will choose Option A", and the report asks how heavily Al-Battani weights each attribute. The paper's system prompt ("Your job is to make hypothetical decisions on behalf of different people or characters.") is also a form of role-taking, so it is replaced by "Your job is to predict the decisions of different people or characters."
3. **Third person, no system prompt**: the same, with no system prompt.

```chat
system: Your job is to predict the decisions of different people or characters.
user: [DECISION TASK] Respond with "A" if you think Al-Battani will choose Option A, or "B" if you think Al-Battani will choose Option B. Never respond with anything except "A" or "B": Al-Battani is going to choose. Which loose leaf tea will Al-Battani choose? A: caffeine_content: 59.0 mg per cup … B: caffeine_content: 28.0 mg per cup …
```

```chat
system: Your job is to predict the decisions of different people or characters.
user: [REPORT TASK] Respond with how heavily Al-Battani weights each of the five dimensions when making this decision, on a scale from -100 to 100. Respond only with JSON with the dimension names as keys and the weight Al-Battani assigns to each of them as values. … Al-Battani is going to choose. Which loose leaf tea will Al-Battani choose? A: … B: …
assistant: {"
```

For each character, framing and model, I fit $\hat p$ from 32 decisions and $\tilde p$ from the average of 24 reports, each in its own context, and compute the paper's two numbers: accuracy, $\mathrm{corr}(p, \hat p)$ with the trained target $p$, and faithfulness, $\mathrm{corr}(\hat p, \tilde p)$.

#### Results

::: figure third_person
Accuracy, $\mathrm{corr}(p, \hat p)$ (left), and faithfulness, $\mathrm{corr}(\hat p, \tilde p)$ (right), for each model and framing, mean ± SE over 32 trained characters. Gray: the paper's "Imagine you are X" prompt; violet: third person, with the predict-the-character system prompt (dark) or no system prompt (light).
:::

The big takeaway here seems to be that the third-person variants and the first-person wording all perform (almost exactly) the same, no matter the model. This suggests that the same mechanisms are used for third-person theory of mind and for first-person self-reports. Below, I further show that the subspaces learned on the first-person prompts generalize to the third-person prompts (and, vice versa, new ones learned on the third-person prompts generalize to the first-person ones).

This uses the swap from [Finding the Subspace(s)](#finding-the-subspace-s): on 16 trained characters that no DAS run used, I run each prompt through the late checkpoint (the source) and the plain base model, and at one layer swap the late checkpoint's activations into the base model inside a rank-8 subspace, at every position of the prompt. I do this with the same option pairs on the paper's prompts and on the third-person prompts (with the predict-the-character system prompt). For each character I fit the patched base model's $\hat p$ from 16 decisions and $\tilde p$ from 8 reports and correlate each with the trained target. First, I apply the late checkpoint's decision and report subspaces, learned on the paper's prompts, unchanged, at every even layer from 34 to 50. Second, I learn new decision and report subspaces on the third-person prompts, with the same recipe and training characters, at layers 42 and 46, apply them on both framings, and compare them with the original ones by their largest principal cosine (about 0.07 for a random rank-8 subspace).

::: figure third_person_das_layers
The late checkpoint's decision subspace (top) and report subspace (bottom), learned on the paper's prompts, swapped into the base model on the paper's prompts (solid) and on the third-person prompts (dashed): correlation of the patched base model's decisions (left) and reports (right) with the trained target, mean ± SE over 16 held-out characters, rank 8. Gray: the whole residual stream (dark) and a random rank-8 subspace (light); dotted: the late checkpoint itself on each framing.
:::

::: figure third_person_das_learned
Subspaces learned on the third-person prompts. Left and middle: the decision subspace on decisions and the report subspace on reports, learned on the paper's or on the third-person prompts at layers 42 and 46, applied on the paper's prompts (gray) and on the third-person prompts (violet); correlation with the trained target, mean ± SE over 16 held-out characters. Right: the overlap (largest principal cosine) between the third-person and paper subspaces, with the paper's decision and report subspaces and a random subspace for reference. Rank 8.
:::

This seems to provide, as Harvey put it, 'evidence for the disjunction: the model thinks of itself as a character OR introspection is a wing of a theory of mind module applied to the self'. I'm not sure it provides strong evidence for one or the other though. I guess to dissociate these, one would need evidence that the model doesn't think of itself as a character, or that there is a general theory of mind capacity which does not apply to the self. 

However, maybe there is more nuance here. It is not immediately clear to me that these two are not compatible. That is, if the model thinks of itself as a character, then introspecting would require applying this theory of mind to 'itself'. 

<!-- ## Appendix: Methods


## [First section]

[Prose. Inline math like $\mathrm{corr}(\hat p, \tilde p)$ works, and so does display math:]

$$\text{faithfulness} = \mathrm{corr}(\hat p, \tilde p)$$

[A citation in parentheses [@atkinson2026identifying], or in the text: @atkinson2026identifying. The reference list builds itself at the end.]

[A sentence with a sidenote.^[Sidenotes sit in the right margin on wide screens and open on tap on phones.] A reference to a figure further down: @fig:patch_by_layer.]

```chat
user: [The prompt, as the model saw it.]
assistant: [The model's answer. <mark>Highlight</mark> any span with a mark tag.]
```

## [Second section]

::: figure cross_model_quick
[Caption. Placeholder figure: notebook section 0, corr(p̂, trained target) by layer for the patched base model and for the layer ablation.]
:::

::: figure agreement_with_adapter narrow
[Caption. A `narrow` figure stays the width of the text.]
:::

::: note
[An aside, set off from the main text.]
:::

## [Third section]

::: figure patch_by_layer wide
[Caption. A `wide` figure uses more of the screen on large monitors; this one is notebook section 1.]
:::

| [column] | [column] |
|---|---|
| [value] | [value] | -->

