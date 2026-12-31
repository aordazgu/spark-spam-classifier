object KNN {
  def unit(v: Map[String, Double]): Map[String, Double] = {
    val norm = math.sqrt(v.valuesIterator.map(x => x * x).sum)
    if (norm == 0) Map.empty else v.map { case (w, x) => w -> (x / norm) }
  }

  // An inverted index avoids scanning every training term for each message.
  class Index(train: Array[Preprocessing.Document], idf: Option[Map[String, Double]])
      extends Serializable {
    private val labels = train.map(_.label)
    private val majority = if (labels.count(_ == "Spam") > labels.length / 2) "Spam" else "Ham"
    private def vector(doc: Preprocessing.Document) =
      unit(idf.map(weights => TFIDF.transform(doc.words, weights)).getOrElse(doc.words))
    private val postings = train.indices.iterator.flatMap { i =>
      vector(train(i)).iterator.map { case (w, x) => (w, i, x) }
    }.toArray.groupBy(_._1)

    def predict(doc: Preprocessing.Document, ks: Array[Int]): Array[String] = {
      require(ks.nonEmpty && ks.forall(k => k > 0 && k <= labels.length))
      val scores = Array.fill(labels.length)(0.0)
      vector(doc).foreach { case (w, value) =>
        postings.get(w).foreach(_.foreach { case (_, i, x) => scores(i) += x * value })
      }
      // Break equal cosine scores by sample order. Ignore zero similarities.
      val nearest = scores.indices.filter(scores(_) > 0).sortBy(i => (-scores(i), i)).take(ks.max)
      ks.map { k =>
        val neighbors = nearest.take(k)
        val vote = 2 * neighbors.count(i => labels(i) == "Spam") - neighbors.size
        if (vote == 0) majority else if (vote > 0) "Spam" else "Ham"
      }
    }
  }
}

