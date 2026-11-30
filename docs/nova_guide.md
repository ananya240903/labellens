# Assigning a NOVA group by hand

One page for reviewing `photos/labels.csv`. NOVA sorts foods by how much
industrial processing they have had, not by how healthy they are. Source: Monteiro
et al., "Ultra-processed foods: what they are and how to identify them", *Public
Health Nutrition* 2019.

## The four groups

| Group | Meaning | Typical ingredient list | Examples |
|---|---|---|---|
| 1 | Unprocessed or minimally processed | One food, or a few whole foods; nothing added except perhaps water | rice, atta, dal, plain milk, plain curd, whole spices, coconut water |
| 2 | Processed culinary ingredients | A substance extracted from a group 1 food, used for cooking | oil, ghee, butter, sugar, jaggery, salt, honey |
| 3 | Processed foods | Group 1 food + salt, sugar or oil (group 2); usually 2–5 ingredients; could be made in a kitchen | salted nuts, pickles, paneer, plain bread, cheese, canned vegetables |
| 4 | Ultra-processed | Contains at least one ingredient you would not find in a kitchen | soft drinks, biscuits, instant noodles, flavoured yoghurt, protein bars |

## Decide in three questions

1. **Is there any group 4 marker in the list?** If yes, the product is group 4,
   whatever else it contains. Markers:
   - *Cosmetic additives:* flavours or flavouring substances (natural or
     artificial), colours, emulsifiers, sweeteners, thickeners, stabilisers,
     flavour enhancers, glazing, foaming, anti-foaming, bulking, gelling and
     carbonating agents.
   - *Industrial substances:* maltodextrin, glucose or fructose syrup, invert
     sugar, dextrose, hydrolysed or isolated protein, whey protein, casein,
     hydrogenated or interesterified oil, modified starch, mechanically
     separated meat.
2. **If not: is it a single cooking ingredient** (oil, sugar, salt, ghee, honey)?
   Then group 2.
3. **If not: has salt, sugar, oil or vinegar been added to a whole food**, or has
   it been fermented, cured, smoked or canned? Then group 3. Otherwise group 1.

## Cases that are easy to get wrong

- **Preservatives, antioxidants, acidity regulators and raising agents do not by
  themselves make a product group 4.** They extend shelf life or make dough rise;
  they are not "cosmetic". Pickle with a preservative is still group 3.
- **Added vitamins and minerals** (fortified atta, iodised salt, fortified oil) do
  not change the group.
- **"Spices and condiments"** is a group 1 ingredient. "Flavour" or "flavouring
  substances" is a group 4 marker.
- **Refined flour (maida)** on its own is group 1. Refined vegetable oil is group 2.
- **A carrier in a spice** (hing with gum arabic and flour) is a borderline 3 or 4:
  pick one and say why in `notes`.
- **Judge only what is printed.** If the label lists three kitchen ingredients, it
  is not group 4 because the brand is a big one.

## How to review the sheet

For each row with `usable = yes`:

1. Open the image and check `typed_ingredients` against it. Fix typing errors.
2. Read `nova_draft` and the reason in `notes`. Change `nova_draft` if you
   disagree.
3. Set `nova_reviewed_by_owner` to `yes`.

Rows marked "Borderline" in `notes` deserve the most attention. When every usable
row says `yes`, re-run `python -m labellens.eval.real_photos`; the result is then
written to `results/real_photos.json` instead of the provisional file.
