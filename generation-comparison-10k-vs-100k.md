# Neptune generation comparison at step 5,100

Both runs began from the same step-1,100 checkpoint. This report uses all ten finished prompts at a 40-token limit and five unfinished prompts at a 128-token limit from the existing generation evaluation. Each prompt uses seeds 42, 43, and 44 for both checkpoints. Every output is included.

## Settings and reproduction

Generation ran on CPU in evaluation and inference mode. Each sample reset the PyTorch seed. Temperature was 0.8 and context was limited to the latest 256 IDs. The recorded token count excludes the end-of-text marker. End-of-text means that marker was sampled; limit means every allowed draw produced a text token.

Run the following from the project root, replacing the prompt, seed, limit and checkpoint path with those shown in a row:

```sh
.venv/bin/python - 'The turtle had to cross the stream before sunset.' 42 40 checkpoints/scale_100k/best.pt <<'PYTHON'
import sys
import torch
from tokenizers import Tokenizer
from generate import generate
from model import NeptuneModel
prompt, seed, limit, path = sys.argv[1:]
model = NeptuneModel().eval()
model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
tokenizer = Tokenizer.from_file('tokenizer/tokenizer.json')
torch.manual_seed(int(seed))
print(generate(model, tokenizer, prompt, int(limit), 0.8, 'cpu'))
PYTHON
```

- 10k checkpoint `checkpoints/full_best.pt`, SHA-256 `b82ab614e055e5b21b32cf796ff4ed254caefeb0f7de9cf637256fbc205d3cb1`, full-validation loss 2.920112.
- 100k checkpoint `checkpoints/scale_100k/best.pt`, SHA-256 `da9b6996a9c1d75d4b4b9da2d8f9704237aa3c1fa4b3d7506f31467b01dac443`, full-validation loss 2.894521.
- PyTorch 2.15.0 and tokenizers 0.23.3.

## Judgments

Subject asks whether the opening's main character, object, or situation remains relevant. Repetition flags conspicuous recycled wording. Malformed flags clearly fused or invented words while excluding plausible names and grammar errors. Resolved requires a coherent outcome for the opening situation. These are qualitative readings of the visible text; a sampled end marker or closing phrase alone does not count as resolution.

## Summary

| Run | Limit | Samples | End-of-text | Limit | Subject | Repetition | Malformed | Resolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | 40 | 30 | 10 | 20 | 0 | 8 | 5 | 0 |
| 10k | 128 | 15 | 10 | 5 | 1 | 10 | 3 | 0 |
| 100k | 40 | 30 | 9 | 21 | 1 | 3 | 5 | 0 |
| 100k | 128 | 15 | 12 | 3 | 2 | 4 | 6 | 0 |

The 100k checkpoint scored 2.894521 on full validation, compared with 2.920112 for the 10k checkpoint, a reduction of 0.025591. On the turtle prompt at seed 42, 10k stopped immediately while 100k continued but drifted to a king. On the boat opening at seed 42, 10k stopped after five tokens, while 100k ran longer without resolving the boat's situation. These matched cases show why longer output does not by itself mean better subject continuity. The samples are a small qualitative comparison, while the losses measure next-token prediction across the validation stream.

## Results across all recorded outputs

The table above was checked against all 90 output blocks and their individual judgments. Each 40-token group has 30 runs and each 128-token group has 15. Stop counts add to the group size, and every token-limit entry records exactly 40 or 128 new text tokens.

With the 40-token limit, subject continuity was marked **0/30 for 10k** and **1/30 for 100k**. Repeated phrases fell from **8/30 to 3/30**. Malformed words were marked **5/30 in each**. Sensible resolutions were **0/30 in each**. End-of-text stops were **10/30 and 9/30**, leaving **20/30 and 21/30** token-limit hits, respectively.

With the 128-token limit, subject continuity was **1/15 for 10k** and **2/15 for 100k**. Repetition was **10/15 and 4/15**. Malformed words were **3/15 and 6/15**. Resolutions were **0/15 in each**. End-of-text stops were **10/15 and 12/15**, leaving **5/15 and 3/15** token-limit hits.

The 100k run had lower validation loss and fewer flagged repetitions in this panel. Its subject and resolution counts remained low, while the 128-token panel had more flagged malformed words. These are paired samples from three seeds per prompt, so the counts describe this panel rather than a general quality rate. Borderline judgments include the five-token boat continuation, which mentions the boat without developing an event, and the bear continuation that repeats “bear” but quickly ends. Some unusual strings could be names, encoding artifacts, or malformed words, and the repetition threshold depends on the reader. The original outputs below allow those calls to be reviewed.

## Every matched output

### 40-token limit

#### 1. Mara planted a sunflower seed in an old boot.

##### Seed 42

**10k** · end-of-text · 23 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Mara planted a sunflower seed in an old boot. He took the whole office and put all the rip back home and went for his brave things for the day.
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Mara planted a sunflower seed in an old boot. He took the big tower and put all the rip. He was very happy and brave.

He carefully looked at his dad and thought it was a gift. He was a nice show,
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
Mara planted a sunflower seed in an old boot.

The fox smiled and said, "I'm sorry for the rabbit. I was a helpful little place, and I'm here every day."

The rabbit was so proud with the rabbit
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Mara planted a sunflower seed in an old boot.

One day, a boy named Tim went to the park with his toy car. He walked to the park and found a big box inside. He looked at it and saw a big bag.
```

##### Seed 44

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Mara planted a sunflower seed in an old boot.

At the magical journey, she saw a big yellow cloud in the middle. The Coral and said, "hello, Beth, you're going to the other child! H
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Mara planted a sunflower seed in an old boot.

At school's office, Tommy saw a big yellow tree in the hill. The tree was very sad and he wanted to help her.

His mom was sad, and looked at him
```

#### 2. The turtle had to cross the stream before sunset.

##### Seed 42

**10k** · end-of-text · 0 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The turtle had to cross the stream before sunset.
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
The turtle had to cross the stream before sunset. But the wind kept walking, where all the none of her body had seen rusters for the day.

The king was very proud of her creatival and gave her a hug
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
The turtle had to cross the stream before sunset.

The fox smiled and said, "You're welcome, but be kind and kind."

So, Lilly walked to the pond and listened to the pond, and opened with a big
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The turtle had to cross the stream before sunset.

The cat and the witch felt very excited and said, "Thank you, Mom. The cat, my teddy bear here for helping you see your teeth cone, and your car is very
```

##### Seed 44

**10k** · end-of-text · 27 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
The turtle had to cross the stream before sunset.

The two friends were happy and thanked them for being so kind and destroyed for being so kind and grateful for being kind.
```

**100k** · end-of-text · 22 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The turtle had to cross the stream before sunset.

At the night, the old man took a bite of the food and they had a fun day.
```

#### 3. Ben heard a tiny bell inside his lunch box.

##### Seed 42

**10k** · limit · 40 new text tokens · Subject no · Repetition yes · Malformed yes · Resolved no

```text
Ben heard a tiny bell inside his lunch box. He took the car to the rail. The sun was going to a field. It was a boatble. It was a big pond. It had had pricked out of his metal eyes
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
Ben heard a tiny bell inside his lunch box. He took the big tower and put his toy ruster and the truck fell into the map.

One day, Bobo saw a big red car on the ground. The cat wanted to go
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Ben heard a tiny bell inside his lunch box. He asked him what was.

Lily said, "I don't know you can help you go away, but I'm here if he can see it, Lily. I can't have any
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Ben heard a tiny bell inside his lunch box. He asked him what was.

Lily said, "I don't worry hello. Now you have to take my teddy bear to it." 

So, Lily and her mom walked home to
```

##### Seed 44

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Ben heard a tiny bell inside his lunch box. He looked around with his eyes and saw the same face.

Tim rode up his eyes and gave him a big hug and started to cry. His mom smiled and said, "It's okay
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Ben heard a tiny bell inside his lunch box. He looked around with his mom and saw them. He didn't like that he was not being so sad. He wished he wanted to make Beth to get out something else. He looked at the
```

#### 4. Two sisters wanted the last slice of cake.

##### Seed 42

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Two sisters wanted the last slice of cake. But then, she remembered something strange. They rustled and higher. 

Mama said, â€œMommy, letâ€™s go!â€

Mum gave her a big
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
Two sisters wanted the last slice of cake. But then, she still wanted to watch the ice cream cone and the ducks had an idea.

Her mom looked at the picnic and saw that the paint had priies. She felt bad and
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Two sisters wanted the last slice of cake.

"What is that?" asked Mum.

"Sure, can you help," her mother said, "And I keep it!" 

Andy and her tummy opened with a plate
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Two sisters wanted the last slice of cake.

"What is that?" Tom asked.

"Sure, Tom. We have to go away, but we can't have to be careful. Good, no!" Tom says.
```

##### Seed 44

**10k** · end-of-text · 32 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
Two sisters wanted the last slice of cake. So he put on his pajohouse and went to the weight. The pie began to call to catch and the kids all about the toys.
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Two sisters wanted the last slice of cake. She said "I don't want to play with you. We can have fun. This wants to play with it."

Lila and Ben were mad. They saw a big box. They saw
```

#### 5. The red kite got stuck in a pine tree.

##### Seed 42

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The red kite got stuck in a pine tree.

The friends gathered clapping the secret in the sun. The little girl smiled and said, 'Look!''

The little girl was very sleepy. She said to her friends, "
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
The red kite got stuck in a pine tree. But the wind kept walking, where all the none of them and each other rusters were the best of friends.

One day, the little girl wanted to play with her friends,
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
The red kite got stuck in a pine tree.

The cat was scared. The cat said, "I don't know you were going to go away, but I can't see it."

The cat was scared, but the cat
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The red kite got stuck in a pine tree.

The cat and the witch felt very excited and said, "Don't worry, I am faster, but I can't see." 

So, they started to play with the motor
```

##### Seed 44

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The red kite got stuck in a pine tree.

The pirate's eyes lit up and closer to see what the weight. The tree was a bit of a few minutes. The kite would take the flower to the egg. The birds
```

**100k** · end-of-text · 22 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The red kite got stuck in a pine tree.

At the end of its beauty of the day, the little fish and they had a fun day.
```

#### 6. A shy dragon practiced saying hello.

##### Seed 42

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
A shy dragon practiced saying hello. But then, the dragon was still happy. The sun was going back to her friends.

When the plane drove away, the family was so lucky to learn. He was no longer lonely,
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
A shy dragon practiced saying hello. But then, the puazine in ruck his hands and went back home.

When the fire was so happy to be able to move the girl. He was able to show her
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
A shy dragon practiced saying hello. You have to go to the witch and I will get you soon."

The two children said, "Yes, please!"

The children taken on a crunchdy with the dragon
```

**100k** · end-of-text · 36 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
A shy dragon practiced saying hello. You are very smart and kind. You are very lucky. That does not yours anymore. Now you have to respect each other. Be kind to be careful and respect respectful.
```

##### Seed 44

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
A shy dragon practiced saying hello. Now I'm glad you know what you are doing?"

Lily looked at the mouse smiled. She said, "Yes, Mommy. Beth, you're going to the mouse. You are
```

**100k** · end-of-text · 11 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
A shy dragon practiced saying hello. Now he had been more important than to save them.
```

#### 7. Grandpa and Jo were baking bread when the lights went out.

##### Seed 42

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Grandpa and Jo were baking bread when the lights went out. But then, they decided to raise the rise.

Ella said to him for help and left the house. With a few tries to paint on the rest of the nice show,
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Grandpa and Jo were baking bread when the lights went out. But then, they saw a raft in the sun. The little girl had an idea. She shouted out to her house and took out a bite of paint on the table.

"What
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Grandpa and Jo were baking bread when the lights went out.

Peter smiled and said, "I'm sorry, but be kind and I love you."

So Finnie and went back to the field and started to play with the next
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Grandpa and Jo were baking bread when the lights went out.

"What is that?" the two very excited and said, as she dropped.

The place could try to fly up and went back to the field.

"OK," said
```

##### Seed 44

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Grandpa and Jo were baking bread when the lights went out.

At first, Dave saw the other kids playing with a big spoon. They had a fun day and they went to see the strange vegetables.

They brought the tube and looked at the
```

**100k** · end-of-text · 32 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Grandpa and Jo were baking bread when the lights went out. They looked around with their hands and saw many friends, animals, and we rode them for being so beautiful!" they waved goodbye to the pond with their toys.
```

#### 8. A toy train lost one of its wheels.

##### Seed 42

**10k** · end-of-text · 0 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
A toy train lost one of its wheels.
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
A toy train lost one of its wheels. But then, she still loved raft. She never forgot her body before.

One day, Lily's mom called for dinner. She also helped her wash her hands and her blocks look for
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
A toy train lost one of its wheels. It asked her mom for help.

"Mom, I can be kind and kind," her mom said, and told her to bend.

"Me too, Ben," her mom
```

**100k** · end-of-text · 31 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
A toy train lost one of its wheels. It asked Peter what you had.

The star was sad and felt happy. He had found an place, and that was the best day ever.
```

##### Seed 44

**10k** · end-of-text · 20 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
A toy train lost one of its wheels. Now he had been able to go home. And every time, the monster rode the dirty tree.
```

**100k** · end-of-text · 15 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
A toy train lost one of its wheels. Now he had been more important to be patient and helping with every day.
```

#### 9. The puppy hid under the bed during the storm.

##### Seed 42

**10k** · end-of-text · 0 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The puppy hid under the bed during the storm.
```

**100k** · end-of-text · 17 new text tokens · Subject yes · Repetition no · Malformed no · Resolved no

```text
The puppy hid under the bed during the storm. But the puppy kept walking, where all the none of them and each other.
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
The puppy hid under the bed during the storm.

The fox smiled and wreled very happy and said, ' kind and I love you."

So Fuzie and went back to the field and crunchers with a smile
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
The puppy hid under the bed during the storm.

The cat and the witch felt very happy and safe. The cat and the two walked away and could try to fly the zoo. 

The girl and the little girl became friends.
```

##### Seed 44

**10k** · end-of-text · 32 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
The puppy hid under the bed during the storm.

The pirate's friends went home with the tough animals, the food was very dirty and meeted. People sang, the bears were very amazing.
```

**100k** · limit · 40 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
The puppy hid under the bed during the storm. The little girl smiled and said, "Thank you, little girl. You are very dirty."

The little girl and the little girl smiled. She had a great time, and looked at the
```

#### 10. At the library, Noor found a map inside a book.

##### Seed 42

**10k** · end-of-text · 0 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
At the library, Noor found a map inside a book.
```

**100k** · limit · 40 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
At the library, Noor found a map inside a book. But then, she still loved to watch the kingball with her toys and her friends.

One day, Mia's mom took her to the store to buy some yummy berries. She mixed the
```

##### Seed 43

**10k** · limit · 40 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
At the library, Noor found a map inside a book.

The maga was very clever and very excited. He had discovered a special game.

The brave knight was so proud that he had listened to his friend, and he was so proud
```

**100k** · end-of-text · 37 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
At the library, Noor found a map inside a book.

The cat was scared. He felt very sad and sorry. He did not know anything. He did not like to play with it. He wanted to play with his friends.
```

##### Seed 44

**10k** · end-of-text · 20 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
At the library, Noor found a map inside a book.

At the story about its story. And every time she made sure to wear her friends.
```

**100k** · limit · 40 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
At the library, Noor found a map inside a book. The little girl was very happy and she loved to play with her family.

One day, she was playing with her mom's room with her toys in her room. She had a toy and
```

### 128-token limit

#### 1. One morning, a small bear woke up to find

##### Seed 42

**10k** · limit · 128 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
One morning, a small bear woke up to find a big, fat bird.

The bird flew down and higher until the bird flew higher until the bushes. The bird was amazed and the children cheered for the little bird was no longer lonely.

The little bird was very happy to help with its wing. The little bird flew to the sky and flew around against the garden. It was a little bird on her little girl and she was so surprised that she thought about a very important. She said to the little bird, â€œCan you give me a new tree, my balloon is your beautiful like the birds!â€ The little girl smiled and wiped her happy heart
```

**100k** · end-of-text · 31 new text tokens · Subject yes · Repetition no · Malformed no · Resolved no

```text
One morning, a small bear woke up to find a big, but he was very happy. The bear was so strong and had a big smile on the ground. He loved his picnic and every day.
```

##### Seed 43

**10k** · limit · 128 new text tokens · Subject no · Repetition yes · Malformed yes · Resolved no

```text
One morning, a small bear woke up to find some monster before. He was very happy and very excited.

So the rabbit hopped closer to the place, and found a golden inside. He looked around and crunchers with a bow.

Jim was so amazed at the woods, but he still thought it was brave. He asked the time, "Can I do? I don't know."

The rabbit said, "That's a great idea for you to help me go. I will find a violin for you to sleep?" The rabbit smiled and said "Yes, and we can find something else." No matter what. It lived happily ever look forward
```

**100k** · end-of-text · 100 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
One morning, a small bear woke up to find out what it could do.

When its home, the dog got scared and ran towards her to him, and told him to bend maze. At first, they opened with a lot of fun day. They were all very happy.

When they got home, the smart man took turns to see them, feeling happy and grateful for the dog. Soon they played with the beggenge. The man smiled and said he knew that it was only a good sister.
```

##### Seed 44

**10k** · end-of-text · 53 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
One morning, a small bear woke up to find the little girl with her friends. The little girl was sad because the monster was very dirty and fluffy. The little girl was so happy to be visit the little girl. From then on, the little girl would watch the most special day she would take a nap.
```

**100k** · end-of-text · 22 new text tokens · Subject yes · Repetition no · Malformed no · Resolved no

```text
One morning, a small bear woke up to find the bear.

Inside its home. He jumped up and down, and he had a fun day.
```

#### 2. On the first day of school, Maya wanted to

##### Seed 42

**10k** · end-of-text · 48 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
On the first day of school, Maya wanted to get some of the race.

At the sunset and the ducks went back to visit the other side of the day. With a few days, the girl was so happy and excited to go and have their friends. The end.
```

**100k** · limit · 128 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
On the first day of school, Maya wanted to try some, but everyone else, all the nucks and the magician rusters were the best of friends.

One day, the two friends decided to march around and show them their new toys. They said goodbye to their musicians, and they kept going with their friends. They said goodbye and kept catch their lunch, and from the way together.

They looked at the young man and nodded and said, "Mark! Maybe you do not do what you can have," he didn't know. It is very special. He said. And he must forget to jump and play again.


```

##### Seed 43

**10k** · end-of-text · 50 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
On the first day of school, Maya wanted to study and before him.

The two friends decided to hop and be kind and visit the whole field. But the boy was very kind to be brave and mild.

The boy learned that he was always happy to be a good friend.
```

**100k** · end-of-text · 121 new text tokens · Subject no · Repetition yes · Malformed yes · Resolved no

```text
On the first day of school, Maya wanted to study and before she used.

When she arrived, she arrived at her mum, she found an old meniscutomes. She was taken herself in her room, with a bow.

She pressed a picture of paper and put it on the floor. She was so excited and cried. She jumped out to her mum for her bag and asked her mum, "What are you doing doing?"

Her mum smiled and they both got to bed. Lily was happy to have such a special box of fun day, so and she watched her room with her new friend.
```

##### Seed 44

**10k** · limit · 128 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
On the first day of school, Maya wanted to go to play with his friends. He thought about what was, so he rode to his friends.

Finally, Joe wanted to climb up the door. He reached out and tried to make the door, but he did not be open.

So he got to the door, but the door was still too far. He was sad. His tummy was not mean to and he could not. He wished he would help him find the meal, but he was also curious about his toy.

Joe smiled. He said, "Don't be careful! I'll have to be a kind, so it will get a bit
```

**100k** · end-of-text · 98 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
On the first day of school, Maya wanted to go to play with his friends. He thought about his friends were the best day. The friends were very happy to have a new friend. Beth was so excited to see them and play together, but they could see all over the big.

So, the oler woke up the playground and said goodbye to him out. He was sad, and played with his friends and laughed. In the end, she was very happy. He was always so happy to have learned.
```

#### 3. Deep in the garden, a caterpillar dreamed of

##### Seed 42

**10k** · end-of-text · 64 new text tokens · Subject no · Repetition yes · Malformed yes · Resolved no

```text
Deep in the garden, a caterpillar dreamed of a little girl.

So the girl decided to go going and explore the world. She asked the cave to keep her find the world. Her little girl had a great time and she went back to sleep, but her little one of her. The little girl said that kept going until it got to the adventure.
```

**100k** · limit · 128 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Deep in the garden, a caterpillar dreamed of a banana, but everyone else.

One sunny day, the man saw a big open mouse at the park. It was a big snake. It had a big smile. He wanted to go and he went to invite.

But then, the man was so scared that he got to the truck. He kept catch it. But then, suddenly, he noticed something strange in the pond. It had a lock in his pocket. He said, "I do not know where I can have it!" The old man smiled and said, "Yes, I will be my friends." He learned that though the world did not
```

##### Seed 43

**10k** · end-of-text · 20 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
Deep in the garden, a caterpillar dreamed of them - before this story is important and that it's important to make as kind and be careful.
```

**100k** · end-of-text · 47 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Deep in the garden, a caterpillar dreamed of them - before this story is important for him.â€

So Sammy and his two went to the park and found a golden toy master and a new friend. Ben loved the motor and the animals with his friends.
```

##### Seed 44

**10k** · end-of-text · 47 new text tokens · Subject no · Repetition yes · Malformed yes · Resolved no

```text
Deep in the garden, a caterpillar dreamed of the cave.

Inside, the little girl came to get the food and they had a fun day. The girl was so happy to have fun and the little girl learned that even if you need to make a better rever!
```

**100k** · end-of-text · 49 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
Deep in the garden, a caterpillar dreamed of properly than her journey. But she couldn't get her turn up and ran back home.

Finally, she was happy to have fun and she smiled. From that day on, Betty loved to see all the friendly clouds.
```

#### 4. On a rainy afternoon, Grandpa opened

##### Seed 42

**10k** · limit · 128 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
On a rainy afternoon, Grandpa opened a big, thinking of water, and the rustling tree.

One day, Tom saw a big tree. It was a ball. It had a big smile.

"Can we have their hat," said.

But Tom said. He grabbed the ball and bumped it. They pulled up and ran to the ball. They felt sad.

"Sam, stop! You had fun. Now we can use the ball! Maybe you do, do we can buy it," he said.

Tom smiled and said: "We are very nice, so sweet. Let's get the ball to
```

**100k** · end-of-text · 45 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
On a rainy afternoon, Grandpa opened it and said, "Thank you all the nation are going to each other."

The woman was so happy that she had helped her hard smile and had lots of fun things like this day and now their friends.
```

##### Seed 43

**10k** · end-of-text · 45 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
On a rainy afternoon, Grandpa opened her and before she could see.

Mum tried to grab the edge of the people, but it was too late to be hard. Lucy had to taken on a nap, but with a lot of the same time.
```

**100k** · end-of-text · 121 new text tokens · Subject no · Repetition yes · Malformed yes · Resolved no

```text
On a rainy afternoon, Grandpa opened them - Peter had used.

When they arrived, they had lots of fun. Now they were able to try to play with it. 

And, Jane and Mdy and the two of the animals were leaving and secrets. Jane was so happy to have a new friend. So they both went back to the park every day and found a new stick and they played with their toys. 

From then on, Jane would never forget the lesson. She would always and every day, the big storm of pretty colors and became best friends and she learned to always be kind to do.
```

##### Seed 44

**10k** · limit · 128 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
On a rainy afternoon, Grandpa opened the door.

Inside, Joe saw a big, old man that was very dirty. He wanted to play with his toy car, so he started to offer. 

Suddenly, he saw a big screen on the ground. It was a little scared, but it had up on a banana.

Joe's mom asked, "What's wrong. It's a big storm is the first". Bill was sad. She quickly asked her mom if they could be careful and have to go home.

Joe's mom smiled and said yes, "Okay, give me some food and simple!" 

Joe and
```

**100k** · end-of-text · 100 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
On a rainy afternoon, Grandpa opened the chest.

Inside, Joe saw a big yellow tree in the middle of his tree. He was happy he wanted to know what Beth was. He was so excited and looked at the tree, and he couldn't be able to sit on it.

Bob felt very sad. He was so sad that he went to the party. He had played with his friends and laughed. He couldn't believe it. The deer felt much happier to play with.

The end.
```

#### 5. At the edge of the sea, a little boat was about to

##### Seed 42

**10k** · end-of-text · 5 new text tokens · Subject yes · Repetition no · Malformed no · Resolved no

```text
At the edge of the sea, a little boat was about to get some special treats.
```

**100k** · end-of-text · 124 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
At the edge of the sea, a little boat was about to get some special food. 

He went up in his tree and went for a walk. He had so much fun making his picnic. He could not paint on the rest of the boat anymore, and he was being so happy. He said he could always find new things to look at his friends. 

The queen kept catching around, and from then on, and they rode the lake. They were all so much but they had a wonderful time! The other died the boat was surprised and they all didn't stop playing anymore, and he would never read. And he was so proud of himself.
```

##### Seed 43

**10k** · end-of-text · 62 new text tokens · Subject no · Repetition no · Malformed no · Resolved no

```text
At the edge of the sea, a little boat was about to study and before she could escape.

The animals were amazed by the kind animals, included and could try to fly to see what was wrong. Then the crowers came home to help the animals with their adventure. From that day on, Susie was happy to have fun and healthy food.
```

**100k** · end-of-text · 68 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
At the edge of the sea, a little boat was about to studying before. He felt very happy and very excited.

So Sammy and his two walked down and down and found a golden inside. But he was sad and couldn't wait to try to stay calm with it.

Amy ran home with his friends and they all never played together. They were proud of him again.
```

##### Seed 44

**10k** · end-of-text · 82 new text tokens · Subject no · Repetition yes · Malformed no · Resolved no

```text
At the edge of the sea, a little boat was about to go. They shared some delicious apples and the shore.

The fish and the boat touched the boat and the birds sang in the pond. They made the animals run around the boat. They were so sad that they did not be able to fight. They were having so much fun together.

The bears were so happy. The octopus was safe and they played together all and had a wonderful time.
```

**100k** · limit · 128 new text tokens · Subject no · Repetition no · Malformed yes · Resolved no

```text
At the edge of the sea, a little boat was about to go to the river. The little girl saw a big, strong cat, and a mouse. She wanted to race with her friends, but Beth was too small to play with her. Every day, the cat would sit on the big adventure, but she only wanted to go up on her room.

One day, the girl was playing. She saw a big tree and her cat. The cat was very sad. The girl asked her mom if she could be okay. She said she wanted to be a good idea. She said she could go to bed. She took the firefip out to a big bowl of paper
```

