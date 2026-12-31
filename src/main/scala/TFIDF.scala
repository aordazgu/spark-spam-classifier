object TFIDF {
  def fit(train: Array[Preprocessing.Document]): Map[String, Double] = {
    require(train.nonEmpty && train.forall(_.split == "train"))
    val df = scala.collection.mutable.Map.empty[String, Int].withDefaultValue(0)
    train.foreach(_.words.keys.foreach(w => df(w) += 1))
    df.iterator.map { case (w, n) => w -> math.log(train.length.toDouble / n) }.toMap
  }

  // Dividing TF by its maximum is redundant before L2 normalization.
  def transform(words: Map[String, Double], idf: Map[String, Double]): Map[String, Double] =
    words.collect { case (w, n) if idf.contains(w) => w -> (n * idf(w)) }
}

