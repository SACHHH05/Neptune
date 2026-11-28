# Neptune temperature 0.6 inference experiment

## Fixed method

Checkpoint: `checkpoints/scale_100k/best.pt`, step 5,100 (SHA-256 `da9b6996a9c1d75d4b4b9da2d8f9704237aa3c1fa4b3d7506f31467b01dac443`). The tokenizer, model, CPU device, prompts, seeds 42/43/44, context limit 256, and 40- or 128-new-token limit matched the existing 100k report. Only temperature changed, from 0.8 to 0.6. Each case reset `torch.manual_seed(seed)` and used the unchanged `generate()` function in inference and eval mode. The runner captured each sampled ID to distinguish `<|endoftext|>` from a limit hit; the reported new-token count excludes the end marker.

The local batch command was `PYTHONPATH=. .venv/bin/python /private/tmp/neptune_temperature_run.py`. That runner loaded the checkpoint once, extracted the 15 prompts from the baseline report, reset the seed for each case, and called the unchanged `generate()` function with temperature 0.6. It captured sampled IDs with a temporary wrapper around `torch.multinomial` to record stop reasons. To reproduce an individual output, use the CPU command in the baseline report with its listed prompt, seed, and limit, replacing only `0.8` with `0.6`. The local batch runner was outside this repository; the complete prompt list and output records are preserved below.

## Rubric and predeclared decision

Subject means the opening character, object, or situation remains relevant. Repetition flags conspicuous recycled wording. Malformed flags clearly fused or invented words, excluding plausible names, ordinary grammar errors, encoding artifacts, and fragments at the cap. Resolved requires a coherent outcome for the opening situation; a closing phrase or end marker alone is insufficient. A stop before 10 new tokens is counted separately. For the 15 long samples, the temperature change passes only with at least 3 resolved, at least 3 subject-continuous, no more than 4 repeated, no more than 6 malformed, and zero stops before 10 tokens across all 45 cases.

## Counts

| Temperature | Limit | Samples | End token | Limit hit | Subject | Repetition | Malformed | Resolved | Stops before 10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 40 | 30 | 9 | 21 | 1 | 3 | 5 | 0 | 0 |
| 0.8 | 128 | 15 | 12 | 3 | 2 | 4 | 6 | 0 | 0 |
| 0.6 | 40 | 30 | 8 | 22 | 0 | 13 | 1 | 0 | 0 |
| 0.6 | 128 | 15 | 7 | 8 | 3 | 10 | 1 | 0 | 1 |

## Result and borderline calls

The 128-token candidate met the subject threshold (3/15 versus the required 3/15) and the malformed-word cap (1/15 versus a maximum of 6/15). It failed the resolution threshold (0/15 versus at least 3/15), repetition cap (10/15 versus at most 4/15), and early-stop requirement (one stop before 10 tokens, on the caterpillar opening at seed 44). In the 40-token panel, repetition also rose from 3/30 to 13/30, while malformed words fell from 5/30 to 1/30. Fewer end-token stops overall did not prevent the seven-token stop. Under the predeclared rule, temperature 0.6 is not an improvement to keep.

The three subject-positive long samples are all bear openings. The bear stays visible, but the unfinished “woke up to find” situation never gets a coherent answer; those subject calls are borderline, especially seed 42 when the narrative shifts to a dog. The school opening at seed 42 also has an outing and school-like play, but Maya and the first day of school disappear, so it is marked subject “no.” Repetition calls depend on whether recurring simple words add a new event: the bear at seed 44 and the boat at seed 43 are near that boundary. “Meball” is the one clear fused word in the long candidate set; awkward grammar alone is not marked malformed. One reader applied the rubric, so these flags describe this fixed panel rather than a population rate. A lower temperature cannot by itself repair missing plot structure, and neither an end-token stop nor a token-limit hit is evidence of a resolved story.

## Matched outputs and judgments

Each entry gives both outputs from the same checkpoint, prompt, seed, and limit. Flags are in the order subject / repetition / malformed / resolved, using the rubric above. Baseline flags are transcribed from the existing comparison report; candidate flags are new judgments.

### 40-token limit

#### 1. Mara planted a sunflower seed in an old boot. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Mara planted a sunflower seed in an old boot. He took the big tower and put all the rip. He was very happy and brave.

He carefully looked at his dad and thought it was a gift. He was a nice show,
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Mara planted a sunflower seed in an old boot. He took the big tower and the horse.

One day, a little girl named Lily went to the park with her mommy. She saw a little girl on the slide. She wanted to go
```

#### 1. Mara planted a sunflower seed in an old boot. · seed 43

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Mara planted a sunflower seed in an old boot.

One day, a boy named Tim went to the park with his toy car. He walked to the park and found a big box inside. He looked at it and saw a big bag.
```

**0.6 candidate:** limit, 40 new tokens; flags no/yes/no/no

```text
Mara planted a sunflower seed in an old boot.

One day, a boy named Tim went to the park with his mom and dad. He saw a big box with a book. He had a new friend named Tim. Tim loved to play
```

#### 1. Mara planted a sunflower seed in an old boot. · seed 44

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Mara planted a sunflower seed in an old boot.

At school's office, Tommy saw a big yellow tree in the hill. The tree was very sad and he wanted to help her.

His mom was sad, and looked at him
```

**0.6 candidate:** limit, 40 new tokens; flags no/yes/no/no

```text
Mara planted a sunflower seed in an old boot.

At school's house, Tommy saw a big, strong cat. He was very excited. He had to learn how to do something fun. He had never seen anything before before.


```

#### 2. The turtle had to cross the stream before sunset. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/yes/no

```text
The turtle had to cross the stream before sunset. But the wind kept walking, where all the none of her body had seen rusters for the day.

The king was very proud of her creatival and gave her a hug
```

**0.6 candidate:** end-of-text, 21 new tokens; flags no/no/no/no

```text
The turtle had to cross the stream before sunset. But the wind was still perfect, and the king had a great day of fun things to have fun.
```

#### 2. The turtle had to cross the stream before sunset. · seed 43

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
The turtle had to cross the stream before sunset.

The cat and the witch felt very excited and said, "Thank you, Mom. The cat, my teddy bear here for helping you see your teeth cone, and your car is very
```

**0.6 candidate:** end-of-text, 28 new tokens; flags no/no/no/no

```text
The turtle had to cross the stream before sunset.

The little girl was very happy and very excited. She had a special surprise. She had a big, and a new friend.
```

#### 2. The turtle had to cross the stream before sunset. · seed 44

**0.8 baseline:** end-of-text, 22 new tokens; flags no/no/no/no

```text
The turtle had to cross the stream before sunset.

At the night, the old man took a bite of the food and they had a fun day.
```

**0.6 candidate:** limit, 40 new tokens; flags no/yes/no/no

```text
The turtle had to cross the stream before sunset.

The pirate's friends saw the other friends and said, "You are very dirty and cute. You can't have to be your friends. You can't wait for you, please?"

```

#### 3. Ben heard a tiny bell inside his lunch box. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/yes/no

```text
Ben heard a tiny bell inside his lunch box. He took the big tower and put his toy ruster and the truck fell into the map.

One day, Bobo saw a big red car on the ground. The cat wanted to go
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Ben heard a tiny bell inside his lunch box. He took the big box and put his toy box in his room.

One day, Tom and Lily went to the park with her mom. They saw a big box. They wanted to play
```

#### 3. Ben heard a tiny bell inside his lunch box. · seed 43

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Ben heard a tiny bell inside his lunch box. He asked him what was.

Lily said, "I don't worry hello. Now you have to take my teddy bear to it." 

So, Lily and her mom walked home to
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Ben heard a tiny bell inside his lunch box. He asked him what was wrong.

"I'm sorry, I did not know if you have to be my friend." Ben said, "You are a good friend. I love you too
```

#### 3. Ben heard a tiny bell inside his lunch box. · seed 44

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Ben heard a tiny bell inside his lunch box. He looked around with his mom and saw them. He didn't like that he was not being so sad. He wished he wanted to make Beth to get out something else. He looked at the
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Ben heard a tiny bell inside his lunch box. He looked around and saw a big tree. He was wearing a big spoon and a shiny coin.

"Hello, little bird, Beth, I'm going to the tree!" he said
```

#### 4. Two sisters wanted the last slice of cake. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/yes/no

```text
Two sisters wanted the last slice of cake. But then, she still wanted to watch the ice cream cone and the ducks had an idea.

Her mom looked at the picnic and saw that the paint had priies. She felt bad and
```

**0.6 candidate:** limit, 40 new tokens; flags no/yes/no/no

```text
Two sisters wanted the last slice of cake. But then, she still wanted to watch the ice cream cone and the ducks had an idea. She thought it was a lotion to be fun to have fun.

The girl's parents were
```

#### 4. Two sisters wanted the last slice of cake. · seed 43

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Two sisters wanted the last slice of cake.

"What is that?" Tom asked.

"Sure, Tom. We have to go away, but we can't have to be careful. Good, no!" Tom says.
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Two sisters wanted the last slice of cake.

"What is that?" Tom asked.

"Sure, Tom. We have to go away, but we can't have to be careful. We will be friends again with you.
```

#### 4. Two sisters wanted the last slice of cake. · seed 44

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Two sisters wanted the last slice of cake. She said "I don't want to play with you. We can have fun. This wants to play with it."

Lila and Ben were mad. They saw a big box. They saw
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Two sisters wanted the last slice of cake. She said "I don't want to play with you. Can we have fun today?"

Lily and Ben nodded and said, "Yes, I can. I can do it. But you
```

#### 5. The red kite got stuck in a pine tree. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/yes/no

```text
The red kite got stuck in a pine tree. But the wind kept walking, where all the none of them and each other rusters were the best of friends.

One day, the little girl wanted to play with her friends,
```

**0.6 candidate:** limit, 40 new tokens; flags no/yes/no/no

```text
The red kite got stuck in a pine tree.

The little girl was so happy. She had a great time playing in her garden. Her name was Sarah.

When she was finished, she had a great time. She was so
```

#### 5. The red kite got stuck in a pine tree. · seed 43

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
The red kite got stuck in a pine tree.

The cat and the witch felt very excited and said, "Don't worry, I am faster, but I can't see." 

So, they started to play with the motor
```

**0.6 candidate:** end-of-text, 37 new tokens; flags no/yes/no/no

```text
The red kite got stuck in a pine tree.

The cat and the cat was happy. The cat was happy and happy. The cat was happy and could try to fly the cat. The cat and the cat was happy.
```

#### 5. The red kite got stuck in a pine tree. · seed 44

**0.8 baseline:** end-of-text, 22 new tokens; flags no/no/no/no

```text
The red kite got stuck in a pine tree.

At the end of its beauty of the day, the little fish and they had a fun day.
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
The red kite got stuck in a pine tree.

The pirate's eyes lit up and closer. The little girl looked around and saw a big, and she was very happy. Her mommy took the pillow and said 'I can't have it
```

#### 6. A shy dragon practiced saying hello. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/yes/no

```text
A shy dragon practiced saying hello. But then, the puazine in ruck his hands and went back home.

When the fire was so happy to be able to move the girl. He was able to show her
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/yes/no

```text
A shy dragon practiced saying hello. But then, the queen was still happy. The sun was going to keep her rusters were the best of friends. 

One day, the two friends decided to play with their toys,
```

#### 6. A shy dragon practiced saying hello. · seed 43

**0.8 baseline:** end-of-text, 36 new tokens; flags no/yes/no/no

```text
A shy dragon practiced saying hello. You are very smart and kind. You are very lucky. That does not yours anymore. Now you have to respect each other. Be kind to be careful and respect respectful.
```

**0.6 candidate:** limit, 40 new tokens; flags no/yes/no/no

```text
A shy dragon practiced saying hello. You are very smart and kind. You are very lucky. I don't want to be friends. You have to try to be kind and kind."

"Me too, Ben," Sam says
```

#### 6. A shy dragon practiced saying hello. · seed 44

**0.8 baseline:** end-of-text, 11 new tokens; flags no/no/no/no

```text
A shy dragon practiced saying hello. Now he had been more important than to save them.
```

**0.6 candidate:** end-of-text, 37 new tokens; flags no/yes/no/no

```text
A shy dragon practiced saying hello. I will be with you!"

Tom and Lily were glad they had fun. They had fun and had fun. They were happy. They would never forgot about the cow again.
```

#### 7. Grandpa and Jo were baking bread when the lights went out. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Grandpa and Jo were baking bread when the lights went out. But then, they saw a raft in the sun. The little girl had an idea. She shouted out to her house and took out a bite of paint on the table.

"What
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Grandpa and Jo were baking bread when the lights went out. They took the big tower and the horse.

They looked at each other and smiled. They saw the fire. It was a big snake. It had a big smile.

"Can
```

#### 7. Grandpa and Jo were baking bread when the lights went out. · seed 43

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
Grandpa and Jo were baking bread when the lights went out.

"What is that?" the two very excited and said, as she dropped.

The place could try to fly up and went back to the field.

"OK," said
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Grandpa and Jo were baking bread when the lights went out.

"What is that?" the two friends asked.

So they got to the store to best and to their friends.

"Yes, I have fun!" they said.
```

#### 7. Grandpa and Jo were baking bread when the lights went out. · seed 44

**0.8 baseline:** end-of-text, 32 new tokens; flags no/no/no/no

```text
Grandpa and Jo were baking bread when the lights went out. They looked around with their hands and saw many friends, animals, and we rode them for being so beautiful!" they waved goodbye to the pond with their toys.
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
Grandpa and Jo were baking bread when the lights went out. They had to go to the garden and saw many animals.

"Look, Leo, I'm going to catch!" she said.

The lion smiled and said, "Yes, I
```

#### 8. A toy train lost one of its wheels. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
A toy train lost one of its wheels. But then, she still loved raft. She never forgot her body before.

One day, Lily's mom called for dinner. She also helped her wash her hands and her blocks look for
```

**0.6 candidate:** end-of-text, 15 new tokens; flags no/no/no/no

```text
A toy train lost one of its wheels. But then, the queen was happy and the king had a great day.
```

#### 8. A toy train lost one of its wheels. · seed 43

**0.8 baseline:** end-of-text, 31 new tokens; flags no/no/no/no

```text
A toy train lost one of its wheels. It asked Peter what you had.

The star was sad and felt happy. He had found an place, and that was the best day ever.
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
A toy train lost one of its wheels. It was a new pet.

Lily and Ben are sad. They did not know anything. They did not like to play with it. They wanted to play with Mom and Ben with their toys
```

#### 8. A toy train lost one of its wheels. · seed 44

**0.8 baseline:** end-of-text, 15 new tokens; flags no/no/no/no

```text
A toy train lost one of its wheels. Now he had been more important to be patient and helping with every day.
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
A toy train lost one of its wheels. Do you want to play with me?"

The boy smiled and said, "Yes, I'm glad you like to play with your friends. I will be happy."

The boy and
```

#### 9. The puppy hid under the bed during the storm. · seed 42

**0.8 baseline:** end-of-text, 17 new tokens; flags yes/no/no/no

```text
The puppy hid under the bed during the storm. But the puppy kept walking, where all the none of them and each other.
```

**0.6 candidate:** end-of-text, 34 new tokens; flags no/yes/no/no

```text
The puppy hid under the bed during the storm. But the puppy kept walking, and all the fun never go home again. 

The End kids had so much fun together. They learned to always have fun together.
```

#### 9. The puppy hid under the bed during the storm. · seed 43

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
The puppy hid under the bed during the storm.

The cat and the witch felt very happy and safe. The cat and the two walked away and could try to fly the zoo. 

The girl and the little girl became friends.
```

**0.6 candidate:** end-of-text, 35 new tokens; flags no/yes/no/no

```text
The puppy hid under the bed during the storm.

The cat and the boy was happy. The cat was the best of friends. The cat and the cat were happy. They played together and the cat became friends.
```

#### 9. The puppy hid under the bed during the storm. · seed 44

**0.8 baseline:** limit, 40 new tokens; flags no/yes/no/no

```text
The puppy hid under the bed during the storm. The little girl smiled and said, "Thank you, little girl. You are very dirty."

The little girl and the little girl smiled. She had a great time, and looked at the
```

**0.6 candidate:** end-of-text, 39 new tokens; flags no/yes/no/no

```text
The puppy hid under the bed during the storm. The little girl was happy and thanked the little girl.

The little girl was so happy that she had found a new toy car. She thanked the little girl and continued to play outside.
```

#### 10. At the library, Noor found a map inside a book. · seed 42

**0.8 baseline:** limit, 40 new tokens; flags no/no/no/no

```text
At the library, Noor found a map inside a book. But then, she still loved to watch the kingball with her toys and her friends.

One day, Mia's mom took her to the store to buy some yummy berries. She mixed the
```

**0.6 candidate:** limit, 40 new tokens; flags no/no/no/no

```text
At the library, Noor found a map inside a book.

"What is this?" she asked.

"I don't know," said the caterpillar. "Let's find it!"

So they both grabbed the jar and ran to the
```

#### 10. At the library, Noor found a map inside a book. · seed 43

**0.8 baseline:** end-of-text, 37 new tokens; flags no/no/no/no

```text
At the library, Noor found a map inside a book.

The cat was scared. He felt very sad and sorry. He did not know anything. He did not like to play with it. He wanted to play with his friends.
```

**0.6 candidate:** limit, 40 new tokens; flags no/yes/no/no

```text
At the library, Noor found a map inside a book. The monster was very excited.

When they arrived at the park, they saw a big sign in the park. They walked to the pond and saw a big tree. The dog was a big
```

#### 10. At the library, Noor found a map inside a book. · seed 44

**0.8 baseline:** limit, 40 new tokens; flags no/yes/no/no

```text
At the library, Noor found a map inside a book. The little girl was very happy and she loved to play with her family.

One day, she was playing with her mom's room with her toys in her room. She had a toy and
```

**0.6 candidate:** limit, 40 new tokens; flags no/yes/no/no

```text
At the library, Noor found a map inside a book. The little girl was very happy and she loved to play with her family.

One day, she was playing with her toy car. She saw a big box with a toy box. She saw
```

### 128-token limit

#### 1. One morning, a small bear woke up to find · seed 42

**0.8 baseline:** end-of-text, 31 new tokens; flags yes/no/no/no

```text
One morning, a small bear woke up to find a big, but he was very happy. The bear was so strong and had a big smile on the ground. He loved his picnic and every day.
```

**0.6 candidate:** limit, 128 new tokens; flags yes/yes/no/no

```text
One morning, a small bear woke up to find a big, but he was very happy. He had a big smile on his face and a big, strong bear.

He was very excited and he had a great time. He was so happy that he started to play. He felt like he was always having a lot of fun.

One day, he went to the park to see a big dog. He saw a big dog bark of his tail and picked it up. He was so happy to have it. He was so happy and proud. The dog was happy that he ran back to his dog. He smiled and said, "Thank you, thank you,
```

#### 1. One morning, a small bear woke up to find · seed 43

**0.8 baseline:** end-of-text, 100 new tokens; flags no/no/yes/no

```text
One morning, a small bear woke up to find out what it could do.

When its home, the dog got scared and ran towards her to him, and told him to bend maze. At first, they opened with a lot of fun day. They were all very happy.

When they got home, the smart man took turns to see them, feeling happy and grateful for the dog. Soon they played with the beggenge. The man smiled and said he knew that it was only a good sister.
```

**0.6 candidate:** limit, 128 new tokens; flags yes/yes/no/no

```text
One morning, a small bear woke up to find out what was inside. The bear was so excited that he could see the big tree. He wanted to be, but he was very kind to be brave and he wanted to get a friend.

He was sad and he wanted to give up the big, but he couldn't find it. He looked up and saw a big tree and he was very strong. The bear was very sad and asked his owner, "Can I do not help you go. I play with you and I have some food?" The bear said, "Yes, let's find a good team." The bear smiled and said, "Yes, look,
```

#### 1. One morning, a small bear woke up to find · seed 44

**0.8 baseline:** end-of-text, 22 new tokens; flags yes/no/no/no

```text
One morning, a small bear woke up to find the bear.

Inside its home. He jumped up and down, and he had a fun day.
```

**0.6 candidate:** end-of-text, 104 new tokens; flags yes/yes/no/no

```text
One morning, a small bear woke up to find the bear.

Inside the bear saw a big bear. It was a very dirty spot. The bear wanted to ride and started to look for it. The bear was happy and thought it would be fun to see the bear.

The bear was sad and couldn't wait to take the dog. He wanted to play with his friends. The bear was happy and he was so happy. He had a fun day. The bear was happy and always used the toy to ask his toy to make him happy.
```

#### 2. On the first day of school, Maya wanted to · seed 42

**0.8 baseline:** limit, 128 new tokens; flags no/no/yes/no

```text
On the first day of school, Maya wanted to try some, but everyone else, all the nucks and the magician rusters were the best of friends.

One day, the two friends decided to march around and show them their new toys. They said goodbye to their musicians, and they kept going with their friends. They said goodbye and kept catch their lunch, and from the way together.

They looked at the young man and nodded and said, "Mark! Maybe you do not do what you can have," he didn't know. It is very special. He said. And he must forget to jump and play again.


```

**0.6 candidate:** limit, 128 new tokens; flags no/yes/no/no

```text
On the first day of school, Maya wanted to try some of them. 

He went up and down and saw a big slide. He asked the dog toil. He said he was so excited to learn how to move it.

So he went to the park to play with his friend and said, "Thank you, I love to help you." 

The dog smiled and said, "Yes, little girl. I like to play with you and have fun." They went to the park and swings, and the dog. They were happy. The dog and the dog were very happy. 

And they had a good friend to give the dog and they continued
```

#### 2. On the first day of school, Maya wanted to · seed 43

**0.8 baseline:** end-of-text, 121 new tokens; flags no/yes/yes/no

```text
On the first day of school, Maya wanted to study and before she used.

When she arrived, she arrived at her mum, she found an old meniscutomes. She was taken herself in her room, with a bow.

She pressed a picture of paper and put it on the floor. She was so excited and cried. She jumped out to her mum for her bag and asked her mum, "What are you doing doing?"

Her mum smiled and they both got to bed. Lily was happy to have such a special box of fun day, so and she watched her room with her new friend.
```

**0.6 candidate:** end-of-text, 49 new tokens; flags no/no/no/no

```text
On the first day of school, Maya wanted to go to the beach.

The two friends were all gathered around the pond and were both so happy.

One day, a kind rabbit and the bear had a fun day with the best. They were happy and they were friends.
```

#### 2. On the first day of school, Maya wanted to · seed 44

**0.8 baseline:** end-of-text, 98 new tokens; flags no/no/yes/no

```text
On the first day of school, Maya wanted to go to play with his friends. He thought about his friends were the best day. The friends were very happy to have a new friend. Beth was so excited to see them and play together, but they could see all over the big.

So, the oler woke up the playground and said goodbye to him out. He was sad, and played with his friends and laughed. In the end, she was very happy. He was always so happy to have learned.
```

**0.6 candidate:** end-of-text, 51 new tokens; flags no/no/no/no

```text
On the first day of school, Maya wanted to go to the park. The little girl saw a big yellow tree in the sky. The tree was very happy and waved goodbye to the tree.

The little girl felt happy and she went home with her friends. She had a lot of fun.
```

#### 3. Deep in the garden, a caterpillar dreamed of · seed 42

**0.8 baseline:** limit, 128 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of a banana, but everyone else.

One sunny day, the man saw a big open mouse at the park. It was a big snake. It had a big smile. He wanted to go and he went to invite.

But then, the man was so scared that he got to the truck. He kept catch it. But then, suddenly, he noticed something strange in the pond. It had a lock in his pocket. He said, "I do not know where I can have it!" The old man smiled and said, "Yes, I will be my friends." He learned that though the world did not
```

**0.6 candidate:** limit, 128 new tokens; flags no/yes/no/no

```text
Deep in the garden, a caterpillar dreamed of a big, but it was too heavy. The sun was so strong and had lots of fun playing with happiness.

One day, the queen was playing in the park. He wanted to go and have a hat. He was very happy. He said, "Yes! I want to play with you, I want to catch it!" But he was sad. He said, "I don't know, I want to play with you. Can you teach you how to make the we?"

His mom didn't want to leave him, but she was sad. She wanted to play with his toys. She said, "
```

#### 3. Deep in the garden, a caterpillar dreamed of · seed 43

**0.8 baseline:** end-of-text, 47 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of them - before this story is important for him.â€

So Sammy and his two went to the park and found a golden toy master and a new friend. Ben loved the motor and the animals with his friends.
```

**0.6 candidate:** end-of-text, 108 new tokens; flags no/yes/no/no

```text
Deep in the garden, a caterpillar dreamed of them - a new petals.

One day, the sun was swimming in the sky. The birds could see the sky, and the maze was on the ground. The little girl had a big, and it was a lot of paper. She had a long time and a smart smile on her face.

The girl was so happy and she had a lot of fun. She was so happy to have it for her friend. She knew that it was a friend and she was very happy to have helped her friend.
```

#### 3. Deep in the garden, a caterpillar dreamed of · seed 44

**0.8 baseline:** end-of-text, 49 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of properly than her journey. But she couldn't get her turn up and ran back home.

Finally, she was happy to have fun and she smiled. From that day on, Betty loved to see all the friendly clouds.
```

**0.6 candidate:** end-of-text, 7 new tokens; flags no/no/no/no

```text
Deep in the garden, a caterpillar dreamed of the little girl with her friends.
```

#### 4. On a rainy afternoon, Grandpa opened · seed 42

**0.8 baseline:** end-of-text, 45 new tokens; flags no/no/no/no

```text
On a rainy afternoon, Grandpa opened it and said, "Thank you all the nation are going to each other."

The woman was so happy that she had helped her hard smile and had lots of fun things like this day and now their friends.
```

**0.6 candidate:** limit, 128 new tokens; flags no/yes/yes/no

```text
On a rainy afternoon, Grandpa opened it and said, "Thank you for helping meball with my little girl. You are a good friend."

The girl smiled and said, "That's okay, I'm glad I wanted to play with you. Can I play with you with your doll. But you have to buy things to do. I have to be good at home with you."

So they went to the park and saw a big tree with a big tree. They went to the park and found some ice cream. They saw a new tree and a toy. They were very happy. They had a fun day at the park. The sun was
```

#### 4. On a rainy afternoon, Grandpa opened · seed 43

**0.8 baseline:** end-of-text, 121 new tokens; flags no/yes/yes/no

```text
On a rainy afternoon, Grandpa opened them - Peter had used.

When they arrived, they had lots of fun. Now they were able to try to play with it. 

And, Jane and Mdy and the two of the animals were leaving and secrets. Jane was so happy to have a new friend. So they both went back to the park every day and found a new stick and they played with their toys. 

From then on, Jane would never forget the lesson. She would always and every day, the big storm of pretty colors and became best friends and she learned to always be kind to do.
```

**0.6 candidate:** limit, 128 new tokens; flags no/no/no/no

```text
On a rainy afternoon, Grandpa opened them and juice. He was very happy and very excited.

So Sammy and his mom went to the park and found a big box inside. They looked at the box and opened it. He saw a shiny coin with many colors. He wanted to help, but he was very brave. So he put his toys on the table and found some of the bag and gave it to her.

When Benny got home, he was able to play with. He was sad and he was still looking, but he knew he had to be careful with and find a good friend. He said he loved him and he was always look at
```

#### 4. On a rainy afternoon, Grandpa opened · seed 44

**0.8 baseline:** end-of-text, 100 new tokens; flags no/no/no/no

```text
On a rainy afternoon, Grandpa opened the chest.

Inside, Joe saw a big yellow tree in the middle of his tree. He was happy he wanted to know what Beth was. He was so excited and looked at the tree, and he couldn't be able to sit on it.

Bob felt very sad. He was so sad that he went to the party. He had played with his friends and laughed. He couldn't believe it. The deer felt much happier to play with.

The end.
```

**0.6 candidate:** limit, 128 new tokens; flags no/yes/no/no

```text
On a rainy afternoon, Grandpa opened the door and said, "Let's go to play with your cars."

So Carlie and his friends went to the park with their toys. They saw a big, shiny toy and a big screen. They saw a big sign that was a big, red car. They had a big red car that led him out of toys.

"Look what is," he said. "We can do. We can find it and see if it is. We are very good."

The sun was blue and warm. It looked very hard. It was a special idea. It had a lot of fun. He
```

#### 5. At the edge of the sea, a little boat was about to · seed 42

**0.8 baseline:** end-of-text, 124 new tokens; flags no/yes/no/no

```text
At the edge of the sea, a little boat was about to get some special food. 

He went up in his tree and went for a walk. He had so much fun making his picnic. He could not paint on the rest of the boat anymore, and he was being so happy. He said he could always find new things to look at his friends. 

The queen kept catching around, and from then on, and they rode the lake. They were all so much but they had a wonderful time! The other died the boat was surprised and they all didn't stop playing anymore, and he would never read. And he was so proud of himself.
```

**0.6 candidate:** end-of-text, 111 new tokens; flags no/yes/no/no

```text
At the edge of the sea, a little boat was about to get some special food. 

One day, a big tree and a little girl went to the park with her friends. She saw many animals, animals, and animals. She had a long tail and a small hat and a big smile. She told them to be careful for her friends to be happy. They all played together, and the animals were so happy together. 

The little girl was so happy and said goodbye to her friend. She said goodbye to her friend and the girl was happy. She thanked the other animals and said goodbye.
```

#### 5. At the edge of the sea, a little boat was about to · seed 43

**0.8 baseline:** end-of-text, 68 new tokens; flags no/yes/no/no

```text
At the edge of the sea, a little boat was about to studying before. He felt very happy and very excited.

So Sammy and his two walked down and down and found a golden inside. But he was sad and couldn't wait to try to stay calm with it.

Amy ran home with his friends and they all never played together. They were proud of him again.
```

**0.6 candidate:** limit, 128 new tokens; flags no/no/no/no

```text
At the edge of the sea, a little boat was about to go and see what was.

When they arrived, the ocean got to the pond. It was big, and it was very beautiful. 

The fish had a great day with a lot of fun. He was so excited to see it! 

The frog was so proud of himself, and he got out a lot of the pond. He was so happy and he said, "Good job, we are going to do it!" 

The bird was so happy and thanked the frog, and the dragon all the other kids couldn't believe their things. They were relieved to have found their unique animal friend and look.
```

#### 5. At the edge of the sea, a little boat was about to · seed 44

**0.8 baseline:** limit, 128 new tokens; flags no/no/yes/no

```text
At the edge of the sea, a little boat was about to go to the river. The little girl saw a big, strong cat, and a mouse. She wanted to race with her friends, but Beth was too small to play with her. Every day, the cat would sit on the big adventure, but she only wanted to go up on her room.

One day, the girl was playing. She saw a big tree and her cat. The cat was very sad. The girl asked her mom if she could be okay. She said she wanted to be a good idea. She said she could go to bed. She took the firefip out to a big bowl of paper
```

**0.6 candidate:** end-of-text, 107 new tokens; flags no/yes/no/no

```text
At the edge of the sea, a little boat was about to go to the river. The little girl saw a big, strong cat, and a dog, a cat. She was very happy and wanted to take the cat's house.

The cat saw the cat and wanted to make it open. The cat was so happy and he went on a chair.

The cat was happy to see the cat, and the cat realized he had a new friend. He was very happy to have a new friend to play with. He learned that sometimes sometimes you are not a good idea.
```
