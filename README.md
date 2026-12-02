# WhatsApp_Orders_Are_17_%_Bigger_Should_She_Move_the_Budget_Bivariate_analysis
Part 2: One boutique owner, three new columns, eight steps from correlation to A/B test sizing, and a hidden group that changes the answer-with reproducible numbers
n Part 1, Priya learned that her average order of ₹1,556 was not the norm. The average one was ₹1,092. She needed about 515 orders in a month to get to ₹8 lakh.
Then her marketing lead came back with a new idea. "WhatsApp customers spend more per order. Let's move the budget there."
The dashboard agreed. WhatsApp's average order was ₹1,786. Instagram's was ₹1,527.
Priya had learned not to trust a single number. So she asked for three more columns: how many items were in each order, whether the customer was new or returning, and which channel the order came from.
Now the question was no longer "What is a typical order?" It was "What makes an order bigger, and can we actually change it?"
Where we left Priya
New here? Part 1 followed one column, Order_Amount, through eleven steps. The link to Part 1 here: https://python.plainenglish.io/71-7-of-orders-fell-below-average-heres-why-that-s-normal-540b148ee37f
The short version: the data is synthetic, 1,002 order records for a made-up boutique owner. It is heavily right-skewed, with a mean of ₹1,556, a median of ₹1,092, and a few large orders that bring in a big share of the revenue.
Part 1 ended with an honest limit: one column can show the shape of the data, but not who is in it. Part 2 adds the columns that let her ask who.
Here are the three new columns:
Items_Per_Order: numerical, a count (1 to 16 items).
Customer_Type: categorical, two levels (New or Returning).
Channel: categorical, four levels (WhatsApp, Website, Instagram, Marketplace).

Order_Amount stays numerical and continuous. The mix of data types matters, because the type of data decides the tool:
Number vs. number: do they move together? (correlation, regression)
Number vs. categories: do groups differ? (t-test, Mann-Whitney, ANOVA, Kruskal-Wallis)
Category vs. category: Are they linked? (chi-square)

Here is the roadmap:
Basic: data check, correlation, regression (Steps 1 to 3)
Intermediate: two groups, two categories, four groups (Steps 4 to 6)
Advanced: confounding and experiment sizing (Steps 7 and 8)

Her three questions map onto the steps. 
What makes an order bigger? That is Steps 2 and 3.
Who spends more? That runs through Steps 4 to 6.
Should she move the budget? That is Steps 7 and 8.

The data is built with a fixed random seed, so you can reproduce every number. I left Part 1's Order_Amount column untouched, so the Part 1 results still hold.
