# Neptune story-ending training experiment

## Setup

The experiment resumed from the step-1,100 checkpoint with its saved model, AdamW optimizer, NumPy generator, and PyTorch random states. It used data/train_100k.bin, batch size 8, context length 256, learning rate 0.0003, gradient clipping norm 1.0, and the existing model and tokenizer. Four rows per training batch ended at a story-boundary target and four used the existing random-window sampler. Boundaries were found as ID 0 in the unchanged training token stream. The sampler check confirmed shape (8, 256) for input and target, exact one-position shift, and boundary ID 0 as the last target in all four focused rows.

Run: .venv/bin/python train.py --resume checkpoints/extended_best.pt --train-bin data/train_100k.bin --checkpoint-out checkpoints/ending_focus/best.pt --steps 4000 --full-validation --ending-focus

The MPS run completed 4,000 updates in 101.62 seconds. Full-stream validation evaluated all 212,739 target tokens every 500 updates and improved at each check, so early stopping did not trigger. The best separate checkpoint is checkpoints/ending_focus/best.pt at step 5,100.

| Step | Ending focus train loss | Ending focus validation | Existing 100k validation | Elapsed (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1100 | — | 3.787474 | 3.787474 | 1.82 |
| 1600 | 3.571801 | 3.565864 | 3.557895 | 14.36 |
| 2100 | 3.327019 | 3.389592 | 3.394281 | 26.62 |
| 2600 | 3.159799 | 3.260299 | 3.259723 | 38.99 |
| 3100 | 3.400086 | 3.163419 | 3.156509 | 51.48 |
| 3600 | 3.056746 | 3.079601 | 3.080289 | 64.01 |
| 4100 | 2.932225 | 3.006611 | 3.001452 | 76.49 |
| 4600 | 3.032348 | 2.948001 | 2.942012 | 89.00 |
| 5100 | 2.751152 | 2.893603 | 2.894521 | 101.51 |

## Matched generation method

The exact 10 finished prompts at 40 new tokens and five unfinished openings at 128 new tokens came from generation-comparison-10k-vs-100k.md. Each used seeds 42, 43, and 44, CPU, temperature 0.8, the same tokenizer, and the existing generation function. These are the same 45 prompt, seed, and limit cases used for each of the two original checkpoints (90 recorded baseline outputs). End-of-text means the stop ID was sampled; limit means all available tokens were generated. The count of new text tokens excludes the sampled end-of-text ID. Every output below includes its prompt. This report retains all 45 new samples: 30 at the 40-token limit (10 end-of-text stops, 20 limit hits), and 15 at the 128-token limit (12 end-of-text stops, three limit hits).

## Long-sample judgments

Subject requires the opening's main character, object, or situation to remain relevant. Repetition flags conspicuous recycled wording within a sample. Malformed flags clearly invented or fused words, excluding plausible names and ordinary grammar errors. Resolution requires a coherent outcome for the opening situation. The 15 individual judgments are subjective; the bear at seed 44 is borderline because it retains the bear but does not build a clear plot.

| Opening | Seed | Stop | Subject | Repetition | Malformed | Resolved |
| ---: | ---: | --- | --- | --- | --- | --- |
| 1 | 42 | limit | no | yes | yes | no |
| 1 | 43 | end-of-text | no | yes | no | no |
| 1 | 44 | limit | yes | yes | no | no |
| 2 | 42 | end-of-text | no | yes | yes | no |
| 2 | 43 | end-of-text | no | no | no | no |
| 2 | 44 | end-of-text | no | no | no | no |
| 3 | 42 | end-of-text | no | no | yes | no |
| 3 | 43 | end-of-text | no | yes | yes | no |
| 3 | 44 | end-of-text | no | no | no | no |
| 4 | 42 | end-of-text | no | no | yes | no |
| 4 | 43 | limit | no | no | yes | no |
| 4 | 44 | end-of-text | no | yes | no | no |
| 5 | 42 | end-of-text | no | yes | no | no |
| 5 | 43 | end-of-text | no | no | no | no |
| 5 | 44 | end-of-text | no | no | yes | no |

The ending-focused checkpoint has 0/15 sensible resolutions, 1/15 subject-continuous samples, 7/15 with repeated phrases, and 7/15 with malformed words. The existing 100k checkpoint had 0/15, 2/15, 4/15, and 6/15 respectively. The proposed success thresholds were at least 3 resolutions, subject continuity above 2/15, and no increase in repetition or malformed words. This run met none of them: repetition rose by three samples and malformed words by one. Its full-validation loss was 2.893603, compared with 2.894521 for the existing 100k run. The loss difference is small and does not establish a story-quality gain.

## Every generated output


### 40-token limit

#### Opening 1 · seed 42 · limit · 40 new text tokens

```text
Mara planted a sunflower seed in an old boot. He took the whole office and put all the rise. He was so excited and brave.

He carefully looked at his dad and said: "That's okay, John! Itâ€
```

#### Opening 1 · seed 43 · limit · 40 new text tokens

```text
Mara planted a sunflower seed in an old boot.

The maga was very clever and very excited.

So the fairy ran off, feeling and could try to fly the language taken. The crunchers was so happy
```

#### Opening 1 · seed 44 · limit · 40 new text tokens

```text
Mara planted a sunflower seed in an old boot.

At school's office, Tommy saw a big yellow tree in a hill. The tree was sad and wanted to ride the pepper. Buddy said, â€œYay, go!â
```

#### Opening 2 · seed 42 · limit · 40 new text tokens

```text
The turtle had to cross the stream before sunset. But then, the pupenta went up in his tree and went back into the sky. As the tree looked, the wild tree saw the little girl on the rest of her and said,
```

#### Opening 2 · seed 43 · end-of-text · 4 new text tokens

```text
The turtle had to cross the stream before sunset.

The End
```

#### Opening 2 · seed 44 · end-of-text · 12 new text tokens

```text
The turtle had to cross the stream before sunset.

At the end, the story is very good.
```

#### Opening 3 · seed 42 · limit · 40 new text tokens

```text
Ben heard a tiny bell inside his lunch box. He took the big bite and put all his ice cream. He was very happy and brave.

He left the hammer and ran away from the house. He was so happy to see the thunder
```

#### Opening 3 · seed 43 · limit · 40 new text tokens

```text
Ben heard a tiny bell inside his lunch box.

"What are you doing?" Ben asks. She does not know what "No, you have to do. They do this langes. You can go to the store with the room
```

#### Opening 3 · seed 44 · limit · 40 new text tokens

```text
Ben heard a tiny bell inside his lunch box.

"What's where is that?" Ben asks.

"No, Ben, it's too hot." Sam says.

"Yes, we can play again?" Ben asks.
```

#### Opening 4 · seed 42 · limit · 40 new text tokens

```text
Two sisters wanted the last slice of cake. But then, she still wanted to watch the ice cream. But the cake had an idea.

The amazing crystal started to cry but it was late. A little girl was so excited to go
```

#### Opening 4 · seed 43 · limit · 40 new text tokens

```text
Two sisters wanted the last slice of cake.

"What is that?" Tom asked.

"Sure, Tom. He is angry. He can try to fly here and push the cake and, but it will open it," Tom
```

#### Opening 4 · seed 44 · limit · 40 new text tokens

```text
Two sisters wanted the last slice of cake.

At school's mom saw the sunflbel with a rope that was very dirty. She wanted to answer her mom, but she didn't want to offer.

Her mom asked,
```

#### Opening 5 · seed 42 · limit · 40 new text tokens

```text
The red kite got stuck in a pine tree. But then, the pupenturbinkled his tree and flew away. It was so yummy!

The petalph was so much fun to see the birds and the trees,
```

#### Opening 5 · seed 43 · limit · 40 new text tokens

```text
The red kite got stuck in a pine tree.

The fox smiled and said, "I'm so sorry, Sammy. I will help you go faster, and let's sleep together!" 

And so they both took a big hug and
```

#### Opening 5 · seed 44 · end-of-text · 27 new text tokens

```text
The red kite got stuck in a pine tree.

At the end of its destination, the animals were the best of friends and being so brave and happy. The end.
```

#### Opening 6 · seed 42 · limit · 40 new text tokens

```text
A shy dragon practiced saying hello. But then, the pupenturbink up his tree and went back into the oat. He left the hole and saw a pond. It was so big and cold!

The
```

#### Opening 6 · seed 43 · end-of-text · 37 new text tokens

```text
A shy dragon practiced saying hello.

The fox smiled and said, "I'm sorry, doctor." From then on, the fox and the rabbit knew that this must never bend taken on a beautiful again.
```

#### Opening 6 · seed 44 · end-of-text · 12 new text tokens

```text
A shy dragon practiced saying hello. Now he had been more important than to save someone else.
```

#### Opening 7 · seed 42 · limit · 40 new text tokens

```text
Grandpa and Jo were baking bread when the lights went out. But then, they decided to do all the ice cream. But the reveral is growing for the day.

"You should take care of the laundry," the birds gave the metal bo
```

#### Opening 7 · seed 43 · limit · 40 new text tokens

```text
Grandpa and Jo were baking bread when the lights went out.

"What are you doing?" Lila said. She saw a big box and a big box in the box. They walked to the house and see what was inside.

"Yes,
```

#### Opening 7 · seed 44 · limit · 40 new text tokens

```text
Grandpa and Jo were baking bread when the lights went out.

At school's office, Tommy saw a big yellow tree in the hill. The tree was sad and wanted to ride the pepper. Beth said, â€œYay, go!â
```

#### Opening 8 · seed 42 · end-of-text · 31 new text tokens

```text
A toy train lost one of its wheels. But then, the pupenturbormed down and the rever rusters were so happy to be careful.

The End.
```

#### Opening 8 · seed 43 · limit · 40 new text tokens

```text
A toy train lost one of its wheels.

The cat was scared. He felt very sad and cried. The cat dropped the cat and the cat could not scare anymore. The cat learned to taken on the cat and not take the cat
```

#### Opening 8 · seed 44 · end-of-text · 12 new text tokens

```text
A toy train lost one of its wheels. Now he had been able to go and find someone else.
```

#### Opening 9 · seed 42 · limit · 40 new text tokens

```text
The puppy hid under the bed during the storm. But the puppy kept walking, where all the ice cream kept going and it had rusters for the puppy.

The wild puppy was so pleased for taking care of the ship and the puppy
```

#### Opening 9 · seed 43 · end-of-text · 4 new text tokens

```text
The puppy hid under the bed during the storm.

The End
```

#### Opening 9 · seed 44 · end-of-text · 27 new text tokens

```text
The puppy hid under the bed during the storm.

At the end of its destination, the animals were the best of friends and being so brave and happy. The end.
```

#### Opening 10 · seed 42 · limit · 40 new text tokens

```text
At the library, Noor found a map inside a book. But then, she remembered what she had done and never got her body before.

"I love your favorite thing to find," the snake said.

Molly smiled and gave her a hug
```

#### Opening 10 · seed 43 · limit · 40 new text tokens

```text
At the library, Noor found a map inside a book.

The maga was very clever and very excited.

So the queen ran off, feeling and could try to fly the language taken. Suddenly, the little boy heard a
```

#### Opening 10 · seed 44 · end-of-text · 12 new text tokens

```text
At the library, Noor found a map inside a book. The little girl was so happy and she thanked the boy.
```


### 128-token limit

#### Opening 1 · seed 42 · limit · 128 new text tokens

The bear disappears into a squirrel, tree, and other animals; tree wording repeats and foxlier is malformed.

```text
One morning, a small bear woke up to find it."

A kind squirrel looked up at the big tree and saw a big tree growing for the bushes. He tried to get closer to grab the tree, but the birds flew away. The squirrel fell off his tree and closer to the tree with it. The squirrel kept going until it got to a tree.

The mouse heard a big, scary voice. It was a little foxlier, and the owl stopped behind a tree. The wolf was very scared and the dog was surprised. The puppy didn't know what to do. The lion was sad because the wolf had a friend to give it a hug. He
```

#### Opening 1 · seed 43 · end-of-text · 109 new text tokens

The bear gives way to dogs; dog barked repeats and the ending does not settle the discovery.

```text
One morning, a small bear woke up to find out what it could you.

When it looked all the way, it saw a big bone in the ground. They walked to it and drove away. At the bear saw a big, scary dog. The dog was scared and he did not mean to find it. The dog never gave it to the balls.

But the dog did not make a loud noise. It saw the puppy on the fence. The dog barked and landed on the bench. The dog barked and Lily was happy. He did not understand. The end.
```

#### Opening 1 · seed 44 · limit · 128 new text tokens

The bear remains present, but its actions do not resolve what the picture means; bear was so excited repeats.

```text
One morning, a small bear woke up to find the picture.

Inside, the bear found a big tree in the hill. The bear was very sad and he wanted to help. Buddy was so excited to see the rock.

The bear went back to sleep and had a special way to play with. The bear was so excited, and he touched the sun out. He was so happy. He put on top and laughed the apple. All the animals showed his friends. He was so grateful to be careful and he knew he would be able to understand.

Suddenly, a rabbit appeared. It was an original idea. The rabbit was so big and yellow.
```

#### Opening 2 · seed 42 · end-of-text · 56 new text tokens

Maya disappears; tree wording repeats and treebway is malformed.

```text
On the first day of school, Maya wanted to try some special candy. 

He went up in his tree and went for a walk in the treebway. It was a little bit so high and had a great time!

The princess loved their hat and the day. They were all always made new friends!
```

#### Opening 2 · seed 43 · end-of-text · 52 new text tokens

Maya disappears into Sammy and Tweet without a school outcome.

```text
On the first day of school, Maya wanted to study and see what was.

When it looked all the day, Sammy got hungry and wanted to be, but it was hard. Sammy learned that being sad and crunchy with him. From that day on, Tweet and his hard became friends.
```

#### Opening 2 · seed 44 · end-of-text · 27 new text tokens

Alice replaces Maya and The end follows a different event.

```text
On the first day of school, Maya wanted to go back to her friends.

Alice took a bite of the weight to keep being so brave and happy. The end.
```

#### Opening 3 · seed 42 · end-of-text · 26 new text tokens

The caterpillar disappears; kingball is malformed and The end closes no story.

```text
Deep in the garden, a caterpillar dreamed of a banana, but everyone else were all the kingball. The little girl had rusted for the day. The end.
```

#### Opening 3 · seed 43 · end-of-text · 100 new text tokens

The caterpillar vanishes; never ... again repeats and cribor and velow are malformed.

```text
Deep in the garden, a caterpillar dreamed of decorations and the body had eaten. The cribor sorting and the two friends were able to try to fly the language taken, and crunchers with the motor.

One day, a little girl who was very happy to pick the beautiful velow. She cried out and jumped out to find it. She was so happy that she could help be able to shine. From that day on, she was never forgotten again and never returned again.
```

#### Opening 3 · seed 44 · end-of-text · 22 new text tokens

The caterpillar disappears into friends and swans.

```text
Deep in the garden, a caterpillar dreamed of properly with his friends. He loved to play with every day and the swans at the beach.
```

#### Opening 4 · seed 42 · end-of-text · 48 new text tokens

Grandpa disappears; mech and rusters are malformed, and the closing phrase is disconnected.

```text
On a rainy afternoon, Grandpa opened it and said, "Thank you all the ice cream mech the magician rusters for the day."

The wild animal thought about the package had been able to do and he wanted to have a hat. The end.
```

#### Opening 4 · seed 43 · limit · 128 new text tokens

Grandpa disappears into Lisa; Gooding and Jenes are malformed and the sample cuts off.

```text
On a rainy afternoon, Grandpa opened the monster.

"Look, kids. We are sorry, because it is very good. It is fun and creative. Be kind is not nice. Gooding things can take care of you. But you can make a cake with your friends. Do you want to forgive you?"

Lisa is not a naughty girl and waggy. She does not want to play with the restaurant. But she nod and Jenes. She cannot put it on and carry and eat it. She thinks the doll is very nice and tidy. She does not mean. She tells them to be their mom.

"I
```

#### Opening 4 · seed 44 · end-of-text · 115 new text tokens

Grandpa disappears; was so excited repeats and the moral does not resolve the opening.

```text
On a rainy afternoon, Grandpa opened the door.

Inside, Jimmy saw a big yellow pine that was very dirty. He wanted to answer her and see it. Beth was so excited to see what it looked very nice to make a pet.

Sophie was so excited that she couldn't wait to take the way inside. She asked him if he had enough. After some time, he and her mother was very happy. He was so proud of her meal, always used the fake match.

The moral of the story is: work hard to be kind to others can.
```

#### Opening 5 · seed 42 · end-of-text · 103 new text tokens

The boat disappears into bear and tree scenes; tree and fun wording repeats.

```text
At the edge of the sea, a little boat was about to get some special treats. 

He went up in his tree and went for a walk in the water. He looked at his wild jungle and saw a bright yellow bear's paw. He said, "Let's go get the river." 

So they sat down the tree. The bear smiled and said, "It's I love it, and from others." 

After that, the two of friends had so much fun. They waited with the tree at the park and the bear was happy again.
```

#### Opening 5 · seed 43 · end-of-text · 41 new text tokens

The boat disappears into a generic lesson.

```text
At the edge of the sea, a little boat was about to studying before. He felt very proud of himself. 

At the day, the two of friends and could try to fly the language taken, but still couldn't wait to fit.
```

#### Opening 5 · seed 44 · end-of-text · 43 new text tokens

The boat disappears into a different character; kingdomeshipy is malformed.

```text
At the edge of the sea, a little boat was about to go to the beach. The opera was very tough and she knew that she had to take it home and she went home, knowing she had managed to explore the kingdomeshipy and enjoy it.
```

