# Natural-language search benchmark

The Amazon Reviews 2023 All_Beauty run indexed **112,450 products** and retained **590,259 reviews** across 110,340 products. The previous run used 30,000 products and 142,873 reviews. The review cap rose from 50 to 100 per product.

A query passes when at least one listing in the first 10 results satisfies its criterion. Relevance was judged from listing titles, descriptions, and features, with multiple ASINs allowed per query. The labels come from the three methods’ pooled top 10s and selected verified products outside those results. [Queries and relevance labels](natural_language_queries.json)

| Method | Easy | Medium | Hard | Total |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 15/15 | 14/20 | 0/15 | 29/50 |
| MiniLM + FAISS | 13/15 | 16/20 | 11/15 | 40/50 |
| FAISS + reranker | 15/15 | 19/20 | 15/15 | 49/50 |

The easy and medium queries were fixed before ranking. The 15 hard queries were selected because BM25 missed and a semantic method found a match. The overall scores include those selected cases. All metrics describe this benchmark, with recall measured against the judged ASINs. [Full metrics by difficulty](natural_language_results.json)

| Method | Recall@10 | NDCG@10 | MRR@10 |
| --- | ---: | ---: | ---: |
| BM25 | 0.3113 | 0.3269 | 0.4367 |
| MiniLM + FAISS | 0.3682 | 0.3532 | 0.4804 |
| FAISS + reranker | 0.6610 | 0.6658 | 0.8155 |

On the shower steamer query, the cross-encoder moved **Aromatherapaes De Stress Spa Shower Tablets (4x4.8oz)** from FAISS rank 21 to rank 1. BM25 returned no qualifying product in its first 10.

All three methods missed the request “I want a powder to stop my face looking oily that doesn't leave any tint.” (medium-17).

## All 50 cases

Each cell shows the rank of the first qualifying product. A dash means the first 10 results contained no judged match.

### Easy (15)

| Shopper query | What counts as a hit | BM25 | MiniLM + FAISS | FAISS + reranker |
| --- | --- | ---: | ---: | ---: |
| What is a fragrance-free face moisturizer for dry skin? | A facial moisturizer explicitly described as fragrance-free or unscented and suitable for dry skin. A dual face/body product counts if facial use is explicit. | #1 | — | #3 |
| I'm looking for a mineral face sunscreen with SPF 30 or higher. | A face sunscreen rated at least SPF 30 that is described as mineral or specifies zinc oxide or titanium dioxide as its UV filters without contradictory evidence of organic UV filters. A facial moisturizer with mineral SPF counts if the same conditions are met. | #1 | #1 | #1 |
| Show me a clarifying shampoo that removes styling product buildup. | A shampoo marketed as clarifying or deep-cleansing for buildup from styling or other hair products. A listing that describes removal of product residue counts even if it does not use the term clarifying. | #1 | #6 | #1 |
| I need a leave-in conditioner that helps detangle curly hair. | A leave-in conditioner or leave-in conditioning detangler explicitly intended for curls or for all hair types and described as detangling, improving combability, or smoothing knots. | #1 | #1 | #1 |
| Show me a waterproof black mascara for everyday wear. | A mascara whose listed shade is black or a named black shade and is explicitly described as waterproof. A set counts if it includes a listed black waterproof mascara. | #1 | #1 | #1 |
| I need a clear brow gel to hold my eyebrows in place. | A clear gel for shaping or setting eyebrows. A clear multipurpose lash-and-brow gel counts if the listing describes setting or shaping brows. | #1 | #1 | #2 |
| I want a tinted lip balm with SPF for daytime. | A lip balm or lip moisturizer with an explicitly stated SPF and a visible tint. Clear SPF lip products and tinted balms without an SPF rating are excluded. | #1 | #2 | #1 |
| Show me a stainless steel cuticle nipper for trimming hangnails. | A cuticle nipper with stainless steel construction made for trimming cuticles or hangnails. A kit counts if a qualifying nipper is included. Nail clippers alone and cuticle pushers alone are excluded. | #1 | #1 | #1 |
| I want an acetone-free nail polish remover for regular polish. | An acetone-free remover for conventional nail polish, including liquids, wipes, or pads. Generic nail polish remover counts unless the listing limits its use to a specialty system such as gel or dip. | #4 | #3 | #1 |
| Where can I find a boar bristle hairbrush for fine hair? | A hairbrush with natural boar bristles stated to work for fine or thin hair or all hair types. Mixed boar-and-synthetic bristles count; a brush with synthetic bristles only is excluded. | #1 | #4 | #1 |
| I need a washable makeup sponge for applying liquid foundation. | A washable or reusable makeup sponge intended for liquid foundation. A listing with cleaning instructions is evidence of washability, and a set counts if a qualifying sponge is included. | #4 | #7 | #1 |
| Can you find a travel-size vanilla body mist? | A body or fragrance mist with a stated vanilla scent or note and a bottle labeled travel size or at most 100 mL (3.4 fl oz). A perfume, oil, or unrelated room mist is excluded. | #1 | #1 | #1 |
| Show me an unscented aluminum-free deodorant stick. | A deodorant stick, solid stick, or gel stick explicitly labeled aluminum-free and unscented or fragrance-free. Sprays, roll-ons, pastes in jars, and scented variants are excluded. | #2 | #5 | #1 |
| I'm looking for a whitening toothpaste with fluoride. | A toothpaste whose listing advertises whitening or removal of surface stains and explicitly states that it contains fluoride or names a fluoride compound in its ingredients. | #4 | — | #4 |
| Show me a beard oil with a sandalwood scent. | An oil for beard care with a stated sandalwood fragrance or sandalwood scent note. A grooming kit counts if the included beard oil is specifically identified as sandalwood-scented. | #6 | #1 | #2 |

### Medium (20)

| Shopper query | What counts as a hit | BM25 | MiniLM + FAISS | FAISS + reranker |
| --- | --- | ---: | ---: | ---: |
| I need a mineral face sunscreen that comes in a stick so I can reapply on the go. | A sunscreen stick marked for facial use with mineral-only UV filters such as zinc oxide and titanium dioxide. | — | #7 | #1 |
| Can you find a purple shampoo to tone yellow out of blonde hair? | A purple or violet shampoo marketed to neutralize yellow or brassy tones in blonde, highlighted, or bleached hair. | #1 | #1 | #1 |
| I need a face wash for sensitive skin that has no added fragrance. | A facial cleanser identified as fragrance-free or unscented and suitable for sensitive skin. | #1 | #2 | #1 |
| I want a hand cream with shea butter that won't leave my hands greasy. | A hand cream, hand balm, or hand lotion that contains shea butter and is described as non-greasy or quickly absorbing. | #2 | — | #1 |
| Can you find fake lashes I can put on without lash glue and use again? | Reusable false lashes that attach magnetically or use a built-in self-adhesive mechanism without separate lash glue. | #3 | #4 | #1 |
| Can you find me a waterproof brown mascara instead of black? | Waterproof mascara for eyelashes whose listing confirms a brown or black-brown mascara shade or explicitly includes it in a multipack. Black-only listings, generic color charts, and brown brow pencils fail. | #2 | #1 | #1 |
| Where can I find press-on nails in a short square shape? | Press-on or glue-on artificial nails sold in a short length and square or soft-square shape. | #1 | #4 | #1 |
| Can you find an adult toothbrush that's soft and has a small head? | A manual toothbrush for adults with soft or ultra-soft bristles and a small or compact brush head. | — | — | #8 |
| I want a little electric trimmer with a light so I can see the peach fuzz on my face. | A powered facial hair trimmer or peach-fuzz remover with a built-in light that illuminates the skin or hair during use. | #4 | #1 | #1 |
| I'm looking for a cedar-scented beard oil that doesn't leave it greasy. | A beard-conditioning oil whose listing identifies cedar or cedarwood in the fragrance and describes the oil as non-greasy, lightweight, or fast-absorbing. | — | — | #1 |
| I’m looking for a shower cap with a cloth lining that I can reuse. | A reusable shower cap with a fabric interior, such as terry cloth, microfiber, or satin. | — | #5 | #5 |
| I need a wide-tooth comb with a handle that can hang in the shower. | A wide-tooth comb suitable for wet hair with an integrated hook, loop, or hanging hole. | #3 | #1 | #1 |
| I'm looking for a lavender bath soak with Epsom salt that I can pour into the tub. | A lavender-scented bath salt or bath soak with Epsom salt or magnesium sulfate as an ingredient. Bath bombs and non-lavender variants fail. | #2 | #6 | #1 |
| Can you find a foot cream with urea for my rough heels? | A cream or balm containing urea and marketed to moisturize or soften rough, dry, cracked, or callused feet or heels. | #1 | #1 | #1 |
| I'm after roll-on deodorant that doesn't use aluminum. | A roll-on deodorant described as aluminum-free or free of aluminum salts. Crystal roll-ons containing potassium alum or ammonium alum fail. | #1 | #4 | #1 |
| Where can I get a facial roller made of stainless steel so I can put it in the fridge? | A skin-contact face roller made with stainless steel and intended for cooling, chilling, or cold facial massage. | #1 | #2 | #1 |
| I want a powder to stop my face looking oily that doesn't leave any tint. | A translucent or clear face powder marketed for oil control, matte finish, or shine reduction. | — | — | — |
| I want a satin bonnet I can wear to bed and adjust so it doesn't slip off. | A satin sleep bonnet for adults with an adjustable strap, tie, drawstring, or similar adjustable fit. | #1 | #1 | #2 |
| Can you find a small refillable perfume sprayer that I can take in my carry-on? | A refillable perfume atomizer with spray delivery and a travel-sized capacity. | #1 | #1 | #1 |
| I'm looking for hairspray that holds a style but I can still brush out at the end of the day. | A hairspray that provides styling hold and is explicitly marketed as brushable or easy to brush out. | — | #2 | #1 |

### Hard (15)

| Shopper query | What counts as a hit | BM25 | MiniLM + FAISS | FAISS + reranker |
| --- | --- | ---: | ---: | ---: |
| What should I put on my hair before using a hot flat iron so it does not burn? | A topical heat protectant formulated for use before flat ironing. | — | #6 | #2 |
| How can I soak up grease at my roots between washes without getting my hair wet? | A no-rinse dry shampoo intended to absorb oil between washes. | — | #4 | #1 |
| I can't reach between my shoulder blades when I wash. What can I use? | A bath brush or scrubber designed to reach the back during washing. | — | — | #7 |
| I'm after a little scented tablet that goes on the floor while the hot water is running. | A scented tablet designed to be placed on the shower floor and activated by water. | — | — | #1 |
| I need something for cracked lips that stays on while I sleep. | A moisturizing lip treatment designed for overnight wear. | — | #3 | #1 |
| The skin around my fingernails cracks and peels in the winter. I want something oily to soften the edges. | An oil-based product designed to moisturize cuticles. | — | #2 | #1 |
| What can I stick over a zit so I stop picking at it and it does not rub on my pillow? | An adhesive blemish or hydrocolloid pimple patch designed to cover and protect active facial blemishes. | — | #4 | #9 |
| What can I use so the roots of my thin, limp hair do not lie flat against my head? | A root-lifting or volumizing product marketed for adding body to flat or fine human scalp hair. | — | #3 | #1 |
| I need a padded ring to help my bun look bigger even though my hair is fine. | A bun donut, pad or shaping ring for adding volume to a hair bun. | — | — | #1 |
| I want tiny dry pieces I can wet to wash my hands instead of carrying a bottle of soap. | Portable paper or dissolvable soap sheets made for handwashing. | — | #2 | #1 |
| I want something to twist up after a shower so the ends of my wet hair are not dripping down my shirt. | An absorbent hair towel or turban wrap designed to secure wet hair after washing. | — | #1 | #1 |
| I need a little dark glass bottle that lets me put one drop of my face oil on at a time. | An amber or other dark glass dropper bottle sold for cosmetic oils or serums. | — | #3 | #1 |
| I cannot reach the middle of my back to put moisturizer on it. Is there a tool that does that? | A long-handled applicator or strap designed explicitly to apply lotion to the back. | — | #1 | #1 |
| I want to brush off the powder all over my fingers after filing my nails. | A manicure dust brush specifically designed to sweep off nail filing dust. | — | #1 | #2 |
| What do I put around my hairline so dye does not stain my forehead? | A barrier cream or stain-prevention product specifically sold for protecting skin during hair coloring. | — | — | #9 |
