# Project Proposal - Self Driving Cars

## 1. The Question

Can a self-driving car's future position be predicted by it's current velocity, current location, past locations, proximity nearby agents, and types of agents better than it's current velocity, measured by a model's MAE and RMSE?

## 2. Motivation

This question is very important when considering the AI mechanics and decision-making of a self-driving vehicle. If the car is not able to accurately make descisions while it is driving, it could potentially result in catastrophe, hitting other drivers on the road or potentially running over pedestrians. The safety of self-driving vehicles is asked by not only the companies building them, but those who will interact with them as customers and bystanders.

## 3. Data

Source and link, how you get it, size, time span, the input features, the target

The data was found from [nuScenes](https://www.nuscenes.org/nuscenes) and was relatively easy to get. To access the data, users just need to sign up with an account and download the v1.0 training, validation, and testing meta data. The data was gathered from approximately 15 hours of driving in Boston and Singapore. The data have many feaures, however, I first aim to use ego pose (current and past locations and speeds of the car) and agent data (objects near the car) to predict the speed at different timesteps. The data has 6 future timesteps

## 4. The ML Task

I'll be running regression models to predict the future location of the car.

## 5. Approach

As a baseline model, I'll use the current velocity of the car to predict the location at a future time step. Luckily, the data is already split up into train, validation, and test data, so I will not need to focus on that step. I chose to look at a future location because the that will include potential lane merges/movements in addition to if the car needs to stop or speed up.

## 6. Data Check

The data loaded, the shape of the target variable (`future_tr`) is `(21830, 6, 2)` for the training data.

It's current distribution is seen below:![Change in x and y location](./distribution.png)
We can see that it is skewed to near 0 for sideways location (makes sense as most of the time cars will be driving forward). The location is also skewed towards 0 for the forward location as well (makes sense as this is 0.5s into the future).
## 7. Risks

There is a chance that the data may be too large or complicated to run on local compute. If that is the case, I will consider taking out some features or simplifying the models so that they will work on my personal computers.

## 8. Timeline

Milestones for the 10 weeks of 290B

1. Data exploration, scan through the data
2. Finalize predictors, data preprocessing, modeling brainstorming
3. Start modeling
4. Finish initial modeling
5. Tune models based on validation data
6. Finish model tuning
7. Get test data results
8. Interpret results
9. Write up
10. Polish project, present final product