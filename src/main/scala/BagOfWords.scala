object BagOfWords {
  // One map per document, including a valid empty map for tokenless emails.
  def compute(words: Array[String]): Map[String, Double] =
    words.groupBy(identity).map { case (word, hits) => word -> hits.length.toDouble }
}

