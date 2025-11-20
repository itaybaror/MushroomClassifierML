import numpy as np
import matplotlib.pyplot as plt

### Chi square table values ###
# The first key is the degree of freedom 
# The second key is the p-value cut-off
# The values are the chi-statistic that you need to use in the pruning

chi_table = {1: {0.5 : 0.45,
             0.25 : 1.32,
             0.1 : 2.71,
             0.05 : 3.84,
             0.0001 : 100000},
         2: {0.5 : 1.39,
             0.25 : 2.77,
             0.1 : 4.60,
             0.05 : 5.99,
             0.0001 : 100000},
         3: {0.5 : 2.37,
             0.25 : 4.11,
             0.1 : 6.25,
             0.05 : 7.82,
             0.0001 : 100000},
         4: {0.5 : 3.36,
             0.25 : 5.38,
             0.1 : 7.78,
             0.05 : 9.49,
             0.0001 : 100000},
         5: {0.5 : 4.35,
             0.25 : 6.63,
             0.1 : 9.24,
             0.05 : 11.07,
             0.0001 : 100000},
         6: {0.5 : 5.35,
             0.25 : 7.84,
             0.1 : 10.64,
             0.05 : 12.59,
             0.0001 : 100000},
         7: {0.5 : 6.35,
             0.25 : 9.04,
             0.1 : 12.01,
             0.05 : 14.07,
             0.0001 : 100000},
         8: {0.5 : 7.34,
             0.25 : 10.22,
             0.1 : 13.36,
             0.05 : 15.51,
             0.0001 : 100000},
         9: {0.5 : 8.34,
             0.25 : 11.39,
             0.1 : 14.68,
             0.05 : 16.92,
             0.0001 : 100000},
         10: {0.5 : 9.34,
              0.25 : 12.55,
              0.1 : 15.99,
              0.05 : 18.31,
              0.0001 : 100000},
         11: {0.5 : 10.34,
              0.25 : 13.7,
              0.1 : 17.27,
              0.05 : 19.68,
              0.0001 : 100000}}

def calc_gini(data):
    """
    Calculate gini impurity measure of a dataset.
 
    Input:
    - data: any dataset where the last column holds the labels.
 
    Returns:
    - gini: The gini impurity value.
    """
    gini = 0.0
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    rows = data.shape[0]

    # Rertieve the labels column
    labels = data[:, -1]

    #Unique labels, their counts
    classes, counts = np.unique(labels, return_counts=True)
    probs = counts / rows

    gini = 1 - sum(np.square(probs))
    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return gini

def calc_entropy(data):
    """
    Calculate the entropy of a dataset.

    Input:
    - data: any dataset where the last column holds the labels.

    Returns:
    - entropy: The entropy value.
    """
    entropy = 0.0
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    
    rows = data.shape[0]

    # Rertieve the labels column
    labels = data[:, -1]
    
    #Unique labels, their counts
    classes, counts = np.unique(labels, return_counts=True)

    probs = counts / rows

    entropy = (-1)*sum(np.multiply(probs, np.log2(probs)))

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return entropy

class DecisionNode:

    
    def __init__(self, data, impurity_func, feature=-1,depth=0, chi=1, max_depth=1000, gain_ratio=False):
        
        self.data = data # the data instances associated with the node
        self.terminal = False # True iff node is a leaf
        self.feature = feature # column index of feature/attribute used for splitting the node
        self.pred = self.calc_node_pred() # the class prediction associated with the node
        self.depth = depth # the depth of the node
        self.children = [] # the children of the node (array of DecisionNode objects)
        self.children_values = [] # the value associated with each child for the feature used for splitting the node
        self.max_depth = max_depth # the maximum allowed depth of the tree
        self.chi = chi # the P-value cutoff used for chi square pruning
        self.impurity_func = impurity_func # the impurity function to use for measuring goodness of a split
        self.gain_ratio = gain_ratio # True iff GainRatio is used to score features
        self.feature_importance = 0
    
    def calc_node_pred(self):
        """
        Calculate the node's prediction.

        Returns:
        - pred: the prediction of the node
        """
        pred = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        labels = self.data[:, -1]

        values, counts = np.unique(labels, return_counts=True)

        max_index   = counts.argmax()   # index of the maximum count
        max_feature  = values[max_index]       # the value that occurs most often

        return max_feature
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        # return pred
        
    def add_child(self, node, val):
        """
        Adds a child node to self.children and updates self.children_values

        This function has no return value
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        self.children.append(node)
        self.children_values.append(val)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
    
    def goodness_of_split(self, feature):
        """
        Calculate the goodness of split of a dataset given a feature and impurity function.

        Input:
        - feature: the feature index the split is being evaluated according to.

        Returns:
        - goodness: the goodness of split
        - groups: a dictionary holding the data after splitting 
                  according to the feature values.
        """
        goodness = 0
        groups = {} # groups[feature_value] = data_subset
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        rows = self.data.shape[0]
        
        feature_values = np.unique(self.data[:, feature])

        for val in feature_values:
            groups[val] = self.data[self.data[:, feature] == val]


        #Sum the right hand side of the right hand side
        theSum = 0
        splitInfo = 0
        for _, val in groups.items():
            ratio = len(val)/rows
            
            theSum += ratio*self.impurity_func(val)
            
            splitInfo += ratio*np.log2(ratio)

        goodness = self.impurity_func(self.data) - theSum

        #Check if we need to calculate gainRatio
        if self.impurity_func is calc_entropy and self.gain_ratio == True:
            goodness = goodness/((-1)*splitInfo)

        

        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return goodness, groups
        
    def calc_feature_importance(self, n_total_sample):
        """
        Calculate the selected feature importance.
        
        Input:
        - n_total_sample: the number of samples in the dataset.

        This function has no return value - it stores the feature importance in 
        self.feature_importance
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        self.feature_importance =  (self.data.shape[0]/n_total_sample)*self.impurity_func(self.data)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
    
    def split(self):
        """
        Splits the current node according to the self.impurity_func. This function finds
        the best feature to split according to and create the corresponding children.
        This function should support pruning according to self.chi and self.max_depth.

        This function has no return value
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Remove the label column
        data = self.data[:, :-1]

        n_features = data.shape[1]
        if n_features == 0 or self.depth > self.max_depth:                    # nothing left to split on
            self.terminal = True
            return
        
        # Iterate through features
        best_feature_gos = 0
        best_feature_idx = None
        best_groups = None

        for i in range(n_features):
            gos, groups = self.goodness_of_split(i)
            if gos > best_feature_gos:
                best_feature_idx = i
                best_feature_gos = gos
                best_groups = groups

        
        # Halt if no feature helps
        if best_feature_idx is None or best_feature_gos <= 0:
            self.terminal = True
            return

        # ─── χ² pruning ───────────────────────────────────────────────
        if self.chi < 1:                                   # 1  ⇒  no pruning
            labels = np.unique(self.data[:, -1])           # all class names
            N       = len(self.data)
            chi2    = 0.0

            for subset in best_groups.values():            # each prospective child
                n_j = len(subset)                          # row total
                for lab in labels:
                    O = np.sum(subset[:, -1] == lab)                       # observed
                    E = n_j * np.sum(self.data[:, -1] == lab) / N          # expected
                    if E:                                                  # avoid /0
                        chi2 += (O - E) ** 2 / E

            K = len(labels) - 1                                      # d.o.f
            critical = chi_table[K][self.chi]                             # P cutoff
            if chi2 < critical:                                            # not sig.
                self.terminal = True
                return
        # ───────────────────────────────────────────────────────────────


        # Set the feature of the node
        self.feature = best_feature_idx


        # Add children
        for attribute, subset in best_groups.items():
            # Calculate new matrix without this feature column, and only rows with matching feature attribute
            child_data = np.hstack((subset[:, :best_feature_idx],
                                    subset[:, best_feature_idx+1:]))

            child_node = DecisionNode(data=child_data, impurity_func=self.impurity_func, depth=(self.depth+1), max_depth=self.max_depth, gain_ratio=self.gain_ratio, chi=self.chi)
            self.add_child(child_node, attribute)

            
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

                    
class DecisionTree:
    def __init__(self, data, impurity_func, feature=-1, chi=1, max_depth=1000, gain_ratio=False):
        self.data = data # the training data used to construct the tree
        self.root = None # the root node of the tree
        self.max_depth = max_depth # the maximum allowed depth of the tree
        self.chi = chi # the P-value cutoff used for chi square pruning
        self.impurity_func = impurity_func # the impurity function to be used in the tree
        self.gain_ratio = gain_ratio #
        
    def depth(self):
        def recu_depth(node):
            if node is None or node.terminal == True:
                return 0
            return 1 + max(recu_depth(c) for c in node.children)
        
        return recu_depth(self.root)
        

            

    def build_tree(self):
        """
        Build a tree using the given impurity measure and training dataset. 
        You are required to fully grow the tree until all leaves are pure 
        or the goodness of split is 0.

        This function has no return value
        """
        self.root = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Initialize the root node
        self.root = DecisionNode(data=self.data, impurity_func=self.impurity_func, chi=self.chi, gain_ratio=self.gain_ratio, max_depth=self.max_depth, depth=0)
        # Initialize the queue
        q = []
        q.append(self.root)
        while q:
            v = q.pop()
            v_data = v.data
            
            # Check if all class labels are the same (then node is a leaf)
            labels = v_data[:,-1]
            if len(np.unique(labels)) == 1:
                v.terminal = True

            # Calculate feature importance
            v.calc_feature_importance(self.data.shape[0])

            # Split the node (also sets the feature)
            if not v.terminal:
                v.split()
                for child in v.children:
                    q.append(child)

        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

    def predict(self, instance):
        """
        Predict a given instance
     
        Input:
        - instance: an row vector from the dataset. Note that the last element 
                    of this vector is the label of the instance.
     
        Output: the prediction of the instance.
        """
        pred = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # i_data = instance[:,-1]

        node = self.root
        x = instance.copy() 

        while not node.terminal:
            stem = x[node.feature]

            if stem not in node.children_values:
                # Unseen attribute value in training data: stop here, use majority label
                # print("Value in validation data but not in training data: ",  stem)
                break

            child_idx = node.children_values.index(stem)

            x = np.delete(x, node.feature)

            node = node.children[child_idx]

            

        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return node.pred

    def calc_accuracy(self, dataset):
        """
        Predict a given dataset 
     
        Input:
        - dataset: the dataset on which the accuracy is evaluated
     
        Output: the accuracy of the decision tree on the given dataset (%).
        """
        accuracy = 0
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        y = dataset[:, -1]
        X = dataset[:,:-1]

        correct_preds = 0
        for i, row in enumerate(X):
            model_pred = self.predict(row)
            if model_pred == y[i]:
                correct_preds += 1

        accuracy = correct_preds/len(y)

        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return accuracy
        

def depth_pruning(X_train, X_validation):
    """
    Calculate the training and validation accuracies for different depths
    using the best impurity function and the gain_ratio flag you got
    previously. 

    Input:
    - X_train: the training data where the last column holds the labels
    - X_validation: the validation data where the last column holds the labels
 
    Output: the training and validation accuracies per max depth
    """
    training = []
    validation  = []
    root = None
    for max_depth in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        tree = DecisionTree(data=X_train, impurity_func=calc_entropy, gain_ratio=True, max_depth=max_depth) # entropy and gain ratio
        tree.build_tree()
        training.append(tree.calc_accuracy(X_train))
        validation.append(tree.calc_accuracy(X_validation))
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
    return training, validation


def chi_pruning(X_train, X_test):

    """
    Calculate the training and validation accuracies for different chi values
    using the best impurity function and the gain_ratio flag you got
    previously. 

    Input:
    - X_train: the training data where the last column holds the labels
    - X_validation: the validation data where the last column holds the labels
 
    Output:
    - chi_training_acc: the training accuracy per chi value
    - chi_validation_acc: the validation accuracy per chi value
    - depth: the tree depth for each chi value
    """
    chi_training_acc = []
    chi_validation_acc  = []
    depth = []
    root = None
    for p in [1, 0.5, 0.25, 0.1, 0.05, 0.0001]:
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
        tree = DecisionTree(data=X_train, impurity_func=calc_entropy, gain_ratio=True, chi=p) # entropy and gain ratio
        tree.build_tree()
        depth.append(tree.depth())
        chi_training_acc.append(tree.calc_accuracy(X_train))
        chi_validation_acc.append(tree.calc_accuracy(X_test))
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
        
    return chi_training_acc, chi_validation_acc, depth


def count_nodes(node):
    """
    Count the number of node in a given tree
 
    Input:
    - node: a node in the decision tree.
 
    Output: the number of node in the tree.
    """
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    if node is None:                 # empty tree
        return 0

    # 1 for the current node  +  all descendants
    return 1 + sum(count_nodes(child) for child in node.children)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################





