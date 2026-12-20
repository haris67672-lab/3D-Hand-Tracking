#include <iostream>
#include <string>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/highgui.hpp>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <opencv2/dnn.hpp>
#include<array>
#include<cstdint>
#include <glad/glad.h>
#include<atomic>
#include <GLFW/glfw3.h>
#include<fstream>

using namespace std;

std::mutex ghostMutex;
std::string ghostGesture = "Unknown";

float ghostHandX = 0.0f;
float ghostHandY = 0.0f;

std::atomic<bool> ghostRunning(true);

void print_model_info(Ort::Session& session, const string& modelName)
{
    Ort::AllocatorWithDefaultOptions allocator;

    cout << "\n========== " << modelName << " ==========" << endl;

    
    for (size_t i = 0; i < session.GetInputCount(); i++)
    {
        auto name = session.GetInputNameAllocated(i, allocator);
        auto typeInfo = session.GetInputTypeInfo(i);
        auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
        auto shape = tensorInfo.GetShape();

        cout << "\nInput " << i << endl;
        cout << "Name: " << name.get() << endl;
        cout << "Shape: [";

        for (size_t j = 0; j < shape.size(); j++)
        {
            cout << shape[j];
            if (j < shape.size() - 1)
                cout << ", ";
        }

        cout << "]" << endl;
    }

  
    for (size_t i = 0; i < session.GetOutputCount(); i++)
    {
        auto name = session.GetOutputNameAllocated(i, allocator);
        auto typeInfo = session.GetOutputTypeInfo(i);
        auto tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
        auto shape = tensorInfo.GetShape();

        cout << "\nOutput " << i << endl;
        cout << "Name: " << name.get() << endl;
        cout << "Shape: [";

        for (size_t j = 0; j < shape.size(); j++)
        {
            cout << shape[j];
            if (j < shape.size() - 1)
                cout << ", ";
        }

        cout << "]" << endl;
    }
}

void test_onnx_models()
{
    try
    {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "GhostHandTracking");

        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL
        );

        cout << "\nLoading Palm Detection Model..." << endl;

        Ort::Session palmSession(
            env,
            L"E:\\HAND_TRACKING\\models\\palm_detection_mediapipe_2023feb.onnx",
            options
        );

        cout << "Palm Detection Model loaded!" << endl;

        cout << "\nLoading Hand Landmark Model..." << endl;

        Ort::Session handSession(
            env,
            L"E:\\HAND_TRACKING\\models\\handpose_estimation_mediapipe_2023feb.onnx",
            options
        );

        cout << "Hand Landmark Model loaded!" << endl;

        cout << "\nBoth ONNX models loaded successfully!" << endl;

        print_model_info(palmSession, "PALM DETECTION MODEL");
        print_model_info(handSession, "HAND LANDMARK MODEL");

        cout << "\nPalm Model Inputs: "
            << palmSession.GetInputCount() << endl;

        cout << "Palm Model Outputs: "
            << palmSession.GetOutputCount() << endl;

        cout << "\nHand Model Inputs: "
            << handSession.GetInputCount() << endl;

        cout << "Hand Model Outputs: "
            << handSession.GetOutputCount() << endl;
    }
    catch (const Ort::Exception& e)
    {
        cerr << "\nONNX Model Error: " << e.what() << endl;
    }
}


void test_onnx_runtime() {

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "GhostHandTracking");

        cout << "ONNX Runtime initialized successfully!" << endl;
        cout << "ONNX Runtime version: "
            << OrtGetApiBase()->GetVersionString() << endl;
    }
    catch (const Ort::Exception& e) {
        cerr << "ONNX Error: " << e.what() << endl;
    }
}
void open_camera() {




    cv::VideoCapture cap(0, cv::CAP_DSHOW);

    if (!cap.isOpened()) {
        cout << "Could not open the camera";
        return;
    }

    cv::Mat frame;

    while (true) {

        cap >> frame;

        if (frame.empty()) {
            cout << "Blank frame grabbed";
            break;
        }

        cv::imshow("Camera Feed", frame);

        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
}


void process_command(string input) {

    if (input == "open camera") {
        open_camera();
    }
    else {
        cout << "i dont understand" << endl;
    }
}
cv::Mat cropAndpadFormPalm(
    const cv::Mat& image, cv::Rect2f palmBox, bool forrotation, cv::Point2f& bias
) {
    cv::Point2f size(palmBox.width, palmBox.height);

    cv::Point2f shift(0.0f, 0.0f);

    if (!forrotation) {
        shift.y = -0.4f;
    }
    palmBox.x += shift.x * size.x;
    palmBox.y += shift.y * size.y;
    

   
    cv::Point2f center(palmBox.x + palmBox.width / 2.0f, palmBox.y + palmBox.height / 2.0f);

    float enlargeFactor = forrotation ? 4.f : 3.0f;

    float halfwidth = palmBox.width * enlargeFactor / 2.0f;

    float halfheight = palmBox.height * enlargeFactor / 2.0f;


    int x1 = static_cast<int>(center.x - halfwidth);

    int y1 = static_cast<int>(center.y - halfheight);

    int x2 = static_cast<int>(center.x + halfwidth);

    int y2 = static_cast<int>(center.y + halfheight);


    x1 = std::clamp(x1, 0, image.cols);

    y1 = std::clamp(y1, 0, image.rows);

    x2 = std::clamp(x2, 0, image.cols);

    y2 = std::clamp(y2, 0, image.rows);


    if (x2 <= x1 || y2 <= y1) {
        return cv::Mat();
    }

    cv::Rect roi(x1, y1, x2 - x1, y2 - y1);

    cv::Mat crop = image(roi).clone();

    int sideLength;

    if (forrotation) {
        sideLength = static_cast<int>(std::sqrt(crop.rows * crop.rows + crop.cols * crop.cols));
    }

    else {
        sideLength = std::max(crop.rows, crop.cols);
    }

    int padheigth = sideLength - crop.rows;

    int padwidth = sideLength - crop.cols;

    int top = padheigth / 2;

    int bottom = padheigth - top;

    int left = padwidth / 2;

    int right = padwidth - left;


    bias = cv::Point2f(static_cast<float>(x1 - left), static_cast<float>(y1 - top));

    cv::Mat paddedCrop;

    cv::copyMakeBorder(
        crop, paddedCrop, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0)

    );

    return paddedCrop;
}


cv::Mat rotateHand(
    const cv::Mat& palmCrop,
    const std::vector<cv::Point2f>& palmPoints,
    const cv::Point2f& bias,
    std::vector<cv::Point2f>& rotatedPoints ,
    cv::Mat & inverseRotationMatrix
) {
    if (palmCrop.empty() || palmPoints.size() < 3) {
        return cv::Mat();
    }

    
    cv::Point2f p1(
        palmPoints[0].x - bias.x,
        palmPoints[0].y - bias.y
    );

    cv::Point2f p2(
        palmPoints[2].x - bias.x,
        palmPoints[2].y - bias.y
    );


    float dx = p2.x - p1.x;
    float dy = p2.y - p1.y;

    
    double radians = CV_PI / 2.0 - std::atan2(-dy, dx);

    radians = radians -
        2.0 * CV_PI *
        std::floor((radians + CV_PI) / (2.0 * CV_PI));

    double angle = radians * 180.0 / CV_PI;

    
    cv::Point2f center(
        palmCrop.cols / 2.0f,
        palmCrop.rows / 2.0f
    );

    
    cv::Mat rotationMatrix =
        cv::getRotationMatrix2D(center, angle, 1.0);

    cv::invertAffineTransform(rotationMatrix, inverseRotationMatrix);

    
    cv::Mat rotatedCrop;

    cv::warpAffine(
        palmCrop,
        rotatedCrop,
        rotationMatrix,
        palmCrop.size()
    );

   
    double a = rotationMatrix.at<double>(0, 0);
    double b = rotationMatrix.at<double>(0, 1);
    double tx = rotationMatrix.at<double>(0, 2);

    double c = rotationMatrix.at<double>(1, 0);
    double d = rotationMatrix.at<double>(1, 1);
    double ty = rotationMatrix.at<double>(1, 2);

    
    rotatedPoints.clear();

   
    for (const auto& point : palmPoints) {

        double x = point.x - bias.x;
        double y = point.y - bias.y;

        double newX = a * x + b * y + tx;
        double newY = c * x + d * y + ty;

        rotatedPoints.push_back(
            cv::Point2f(
                static_cast<float>(newX),
                static_cast<float>(newY)
            )
        );
    }

   
    return rotatedCrop;
}



        


std::vector<cv::Point3f> runHandInterference(Ort::Session& handSession, const cv::Mat& normalizedHand, float& confidence) {

    std::vector<cv::Point3f> landmarks;

    confidence = 0.0f;

    if (normalizedHand.empty() || normalizedHand.rows != 224 || normalizedHand.cols != 224 || normalizedHand.type() != CV_32FC3)

    {
        return landmarks;
    }

    cv::Mat inputImage = normalizedHand.isContinuous() ? normalizedHand : normalizedHand.clone();

    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::array<int64_t, 4> inputShape = { 1 ,224 , 224  ,3 };

    size_t inputSize = inputImage.total() * inputImage.channels();

    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(memoryInfo, inputImage.ptr<float>(), inputSize, inputShape.data(), inputShape.size());

    Ort::AllocatorWithDefaultOptions allocator;

    auto inputName = handSession.GetInputNameAllocated(0, allocator);

    const char* inputNames[] = { inputName.get() };

    std::vector<Ort::AllocatedStringPtr> outputNameHolders; 
    std::vector<const char*> outputNames;

    for (size_t i = 0; i < handSession.GetOutputCount(); i++) {
        auto name = handSession.GetOutputNameAllocated(i, allocator);

        outputNameHolders.push_back(std::move(name));

        outputNames.push_back(outputNameHolders.back().get());

    }
    cout << "\nHand model input name: "
        << inputNames[0] << endl;

    cout << "Hand model output names:" << endl;

    for (const char* name : outputNames)
    {
        cout << name << endl;
    }

    std::vector<Ort::Value> outputs = handSession.Run(Ort::RunOptions{ nullptr }, inputNames, &inputTensor, 1, outputNames.data(), outputNames.size());

    if (outputs.size() < 2) {
        return landmarks;
    }

    float* landmarkData = outputs[0].GetTensorMutableData<float>();

    float* confidenceData = outputs[1].GetTensorMutableData<float>();

    confidence = confidenceData[0];

    for (int i = 0; i < 21; i++) {
        float x = landmarkData[i * 3];
        float y = landmarkData[i * 3 + 1];
        float z = landmarkData[i * 3 + 2];

        landmarks.push_back(cv::Point3f(x, y, z));


    }
    return landmarks;


}
float calculateFingerAngle(const cv::Point3f& a, const cv::Point3f& b, const cv::Point3f& c) {
    float vector1X = a.x - b.x;
    float vector1Y = a.y - b.y;

    float vector2X = c.x - b.x;
    float vector2Y = c.y - b.y;

    float length1 = std::sqrt(vector1X * vector1X + vector1Y * vector1Y);

    float length2 = std::sqrt(vector2X * vector2X + vector2Y * vector2Y);

    if (length1 < 0.0001f || length2 < 0.0001f) {
        return 0.0f;
    }

    float dotProduct = vector1X * vector2X + vector1Y * vector2Y;

    float cosine = dotProduct / (length1 * length2);

    cosine = std::max(-1.0f, std::min(1.0f, cosine));

    float angle = std::acos(cosine) * 180.0f / static_cast<float>(CV_PI);

    return angle;
}

std::string recognizeGesture(bool thumb, bool index, bool middle, bool ring, bool little) {

    if (thumb && index && middle && ring && little) {
        return "Open Palm";
    }

    if (!thumb && !index && !middle && !ring && !little) {
        return "Fist";
    }
    if (index && !middle && !ring && !little) {
        return "Pointing";
    }
    if (index && middle && !ring && !little) {
        return "Peace";
    }
    if (thumb && !index && !middle && !ring && !little) {
        return "Thumbs Up";
    }
    return "Unknown";

        
}





const int MAX_GESTURES = 5;

class GestureQueue {
private:
    std::string gestures[MAX_GESTURES];

    int front = 0;
    int rear = -1;
    int count = 0;

public:
    bool isEmpty()
    {
        return count == 0;
    }
    bool isFull() {
        return count == MAX_GESTURES;
    }

    void enqueue(std::string gesture) {
        if (isFull()) {
            dequeue();
        }
        rear = (rear + 1) % MAX_GESTURES;

        gestures[rear] = gesture;
        count++;
    }

    void dequeue() {
        if (isEmpty()) {
            return;
        }
        front = (front + 1) % MAX_GESTURES;
        count--;
    }

    std::string getFront() {
        if (isEmpty()) {
            return "Unknown";
        }
        return gestures[front];
    }
    int getCount() {
        return count;
    }

    void display() {
        for (int i = 0;i < count; i++) {
            int index = (front + i) % MAX_GESTURES;

            std::cout << gestures[index] << " ";
        }
        std::cout << std::endl;
    }

    std::string getMostFrequent() {
        std::string bestGestures = "Unknown";

        int bestCount = 0;

        for (int i = 0; i < count; i++) {
            int index = (front + i) % MAX_GESTURES;

            int frequency = 0;

            for (int j = 0; j < count; j++) {
                int checkIndex = (front + j) % MAX_GESTURES;

                if (gestures[index] == gestures[checkIndex]) {
                    frequency++;
                }
            }
            if (frequency > bestCount) {
                bestCount = frequency;

                bestGestures = gestures[index];
            }
        }
        if (bestCount >= 3) {
            return bestGestures;
        }
        return "Unknown";
    }
};


const int MAX_STACK = 5;

class Stack {

private:
    int arr[MAX_STACK];
    int top = -1;

public:
    bool isEmpty() {
        return top == -1;

    }

    bool isFull() {
        return top == MAX_STACK - 1;
    }

    bool push(int value) {

        if (isFull()) {
            return false;
        }
        top++;
        arr[top] = value;
        return true;
    }

    bool pop(int& removedValue) {
        if (isEmpty()) {
            return false;
        }

        removedValue = arr[top];
        top--;

        return true;
    }

    bool peek(int& topValue) {
        if (isEmpty()) {
            return false;
        }

        topValue = arr[top];

        return true;
    }

    void display() {
        if (isEmpty()) {
            std::cout << "Stack is empty\n";
            return;
        }
        std::cout << "Stack elements: \n";

        for (int i = top; i >= 0; i--) {
            std::cout << arr[i] << std::endl;
        }
    }
};

Stack cubeUndoStack;

int currentRotationMode = 0;
int currentScaleMode = 0;

GestureQueue gestureQueue;
void testGestureQueue()
{
    GestureQueue q;

    q.enqueue("Open Palm");
    q.enqueue("Fist");
    q.enqueue("Peace");
    q.enqueue("Pointing");
    q.enqueue("Thumbs Up");

    std::cout << "Original Queue: ";
    q.display();

    q.dequeue();

    std::cout << "After Dequeue: ";
    q.display();

    q.enqueue("Open Palm");

    std::cout << "After Circular Enqueue: ";
    q.display();
}

std::string numberToGesture(int value);
struct Node {
    int data;
    Node* next = nullptr;
};

class LinkedList {
private:
    Node* head = nullptr;

public:
    void insertAtBeginning(int value) {
        Node* newNode = new Node;
        newNode->data = value;

        newNode->next = head;
        head = newNode;
    }
    void insertAtEnd(int value)
    {
        Node* newNode = new Node;

        newNode->data = value;
        newNode->next = nullptr;

        if (head == nullptr)
        {
            head = newNode;
            return;
        }

        Node* current = head;

        while (current->next != nullptr)
        {
            current = current->next;
        }

        current->next = newNode;
    }

    void display() {
        if (head == nullptr) {
            std::cout << "Link list is empty \n";
            return;
        }
        Node* current = head;
        std::cout << "Link list: \n";

        while (current != nullptr) {
            std::cout << current->data << " ";
            current = current->next;

        }
        std::cout << std::endl;
    }
    void displayGestureHistory()
    {
        if (head == nullptr)
        {
            std::cout << "No gesture history available.\n";
            return;
        }

        Node* current = head;

        std::cout << "\n========== GHOST GESTURE HISTORY ==========\n";

        int count = 1;

        while (current != nullptr)
        {
            std::cout << count << ". "
                << numberToGesture(current->data)
                << std::endl;

            current = current->next;
            count++;
        }

        std::cout << "===========================================\n";
    }
    void deleteFromBeginning()
    {
        if (head == nullptr)
        {
            std::cout << "Linked List is empty\n";
            return;
        }

        Node* temp = head;

        head = head->next;

        delete temp;
    }
    void deleteFromEnd()
    {
        if (head == nullptr)
        {
            std::cout << "Linked List is empty\n";
            return;
        }

        if (head->next == nullptr)
        {
            delete head;
            head = nullptr;
            return;
        }

        Node* current = head;
        Node* previous = nullptr;

        while (current->next != nullptr)
        {
            previous = current;
            current = current->next;
        }

        previous->next = nullptr;

        delete current;
    }
    bool search(int value)
    {
        Node* current = head;

        while (current != nullptr)
        {
            if (current->data == value)
            {
                return true;
            }

            current = current->next;
        }

        return false;
    }
    void saveToFile(const std::string& filename)
    {
        std::ofstream file(filename);

        if (!file.is_open())
        {
            std::cout << "Could not open gesture history file!\n";
            return;
        }

        Node* current = head;

        while (current != nullptr)
        {
            file << current->data << std::endl;

            current = current->next;
        }

        file.close();


        std::cout << "Gesture history saved successfully!\n";
    }
    void loadFromFile(const std::string& filename)
    {
        std::ifstream file(filename);

        if (!file.is_open())
        {
            std::cout << "No previous gesture history found.\n";
            return;
        }

        int value;

        while (file >> value)
        {
            insertAtEnd(value);
        }

        file.close();

        std::cout << "Previous gesture history loaded!\n";
    }
    ~LinkedList()
    {
        Node* current = head;

        while (current != nullptr)
        {
            Node* temp = current;

            current = current->next;

            delete temp;
        }

        head = nullptr;
    }
};
LinkedList gestureHistory;
std::mutex gestureHistoryMutex;




int gestureToNumber(const std::string& gesture)
{
    if (gesture == "Open Palm") return 1;
    if (gesture == "Fist") return 2;
    if (gesture == "Peace") return 3;
    if (gesture == "Pointing") return 4;
    if (gesture == "Thumbs Up") return 5;

    return 0;
}


std::string numberToGesture(int value)
{
    switch (value)
    {
    case 1: return "Open Palm";
    case 2: return "Fist";
    case 3: return "Peace";
    case 4: return "Pointing";
    case 5: return "Thumbs Up";
    default: return "Unknown";
    }
}


void saveGestureHistory()
{
    gestureHistory.saveToFile(
        "E:\\HAND_TRACKING\\gesture_history.txt"
    );
}
void loadGestureHistory()
{
    gestureHistory.loadFromFile(
        "E:\\HAND_TRACKING\\gesture_history.txt"
    );
}
void showGestureHistory()
{
    std::lock_guard<std::mutex> lock(gestureHistoryMutex);

    gestureHistory.displayGestureHistory();
}

struct BSTNode
{
    int data;
    BSTNode* left = nullptr;
    BSTNode* right = nullptr;
};

class BinarySearchTree
{
private:

    BSTNode* root = nullptr;

    BSTNode* insert(BSTNode* current, int value)
    {
        if (current == nullptr)
        {
            BSTNode* newNode = new BSTNode;
            newNode->data = value;
            return newNode;
        }

        if (value < current->data)
        {
            current->left = insert(current->left, value);
        }
        else if (value > current->data)
        {
            current->right = insert(current->right, value);
        }

        return current;
    }

    bool search(BSTNode* current, int value)
    {
        if (current == nullptr)
            return false;

        if (current->data == value)
            return true;

        if (value < current->data)
            return search(current->left, value);

        return search(current->right, value);
    }

    void inorder(BSTNode* current)
    {
        if (current == nullptr)
            return;

        inorder(current->left);
        cout << current->data << " ";
        inorder(current->right);
    }

    void preorder(BSTNode* current)
    {
        if (current == nullptr)
            return;

        cout << current->data << " ";
        preorder(current->left);
        preorder(current->right);
    }

    void postorder(BSTNode* current)
    {
        if (current == nullptr)
            return;

        postorder(current->left);
        postorder(current->right);
        cout << current->data << " ";
    }

    BSTNode* findMinimum(BSTNode* current)
    {
        while (current->left != nullptr)
        {
            current = current->left;
        }

        return current;
    }

    BSTNode* deleteNode(BSTNode* current, int value)
    {
        if (current == nullptr)
            return nullptr;

        if (value < current->data)
        {
            current->left = deleteNode(current->left, value);
        }
        else if (value > current->data)
        {
            current->right = deleteNode(current->right, value);
        }
        else
        {
            if (current->left == nullptr &&
                current->right == nullptr)
            {
                delete current;
                return nullptr;
            }

            if (current->left == nullptr)
            {
                BSTNode* temp = current->right;
                delete current;
                return temp;
            }

            if (current->right == nullptr)
            {
                BSTNode* temp = current->left;
                delete current;
                return temp;
            }

            BSTNode* temp = findMinimum(current->right);

            current->data = temp->data;

            current->right =
                deleteNode(current->right, temp->data);
        }

        return current;
    }

    void destroyTree(BSTNode* current)
    {
        if (current == nullptr)
            return;

        destroyTree(current->left);
        destroyTree(current->right);

        delete current;
    }

    void inorderToFile(BSTNode* current, std::ofstream& file)
    {
        if (current == nullptr)
            return;

        inorderToFile(current->left, file);
        file << current->data << " ";
        inorderToFile(current->right, file);
    }

    void preorderToFile(BSTNode* current, std::ofstream& file)
    {
        if (current == nullptr)
            return;

        file << current->data << " ";
        preorderToFile(current->left, file);
        preorderToFile(current->right, file);
    }

    void postorderToFile(BSTNode* current, std::ofstream& file)
    {
        if (current == nullptr)
            return;

        postorderToFile(current->left, file);
        postorderToFile(current->right, file);
        file << current->data << " ";
    }


public:

    void insert(int value)
    {
        root = insert(root, value);
    }

    bool search(int value)
    {
        return search(root, value);
    }

    void inorder()
    {
        inorder(root);
        cout << endl;
    }

    void preorder()
    {
        preorder(root);
        cout << endl;
    }

    void postorder()
    {
        postorder(root);
        cout << endl;
    }

    void remove(int value)
    {
        root = deleteNode(root, value);
    }

    void saveTraversalsToFile(const std::string& filename)
    {
        std::ofstream file(filename);

        if (!file.is_open())
        {
            cout << "Could not open BST report file!\n";
            return;
        }

        file << "========== GHOST BST REPORT ==========\n\n";

        file << "INORDER:\n";
        inorderToFile(root, file);

        file << "\n\nPREORDER:\n";
        preorderToFile(root, file);

        file << "\n\nPOSTORDER:\n";
        postorderToFile(root, file);

        file << "\n\n======================================\n";

        file.close();

        cout << "BST report saved successfully!\n";
    }


    ~BinarySearchTree()
    {
        destroyTree(root);
        root = nullptr;
    }
};

BinarySearchTree gestureBST;



void saveBSTReport()
{
    std::lock_guard<std::mutex> lock(gestureHistoryMutex);

    gestureBST.saveTraversalsToFile(
        "E:\\HAND_TRACKING\\bst_report.txt"
    );
}


void loadBSTFromHistory()
{
    std::ifstream file(
        "E:\\HAND_TRACKING\\gesture_history.txt"
    );

    if (!file.is_open())
    {
        cout << "Gesture history file not found!\n";
        return;
    }

    int gestureNumber;

    while (file >> gestureNumber)
    {
        if (gestureNumber >= 1 && gestureNumber <= 5)
        {
            gestureBST.insert(gestureNumber);
        }
    }

    file.close();

    cout << "BST rebuilt from gesture history!\n";

    saveBSTReport();
}

struct GraphNode {
    int vertex;
    GraphNode* next = nullptr;
};

class VertexQueue
{
private:
    int* arr;
    int capacity;
    int front;
    int rear;
    int count;

public:
    VertexQueue(int size)
    {
        capacity = size;
        arr = new int[capacity];
        front = 0;
        rear = -1;
        count = 0;
    }

    bool isEmpty()
    {
        return count == 0;
    }

    bool enqueue(int value)
    {
        if (count == capacity)
            return false;

        rear = (rear + 1) % capacity;
        arr[rear] = value;
        count++;

        return true;
    }

    bool dequeue(int& value)
    {
        if (isEmpty())
            return false;

        value = arr[front];
        front = (front + 1) % capacity;
        count--;

        return true;
    }


    ~VertexQueue()
    {
        delete[] arr;
    }
};


class Graph {
private:
    int vertices;
    GraphNode** adjacencyList;

    void writeBFS(ofstream& file, int start)
    {
        bool* visited = new bool[vertices];

        for (int i = 0; i < vertices; i++)
            visited[i] = false;

        VertexQueue q(vertices);

        visited[start] = true;
        q.enqueue(start);

        file << "BFS Traversal: ";

        while (!q.isEmpty())
        {
            int current;
            q.dequeue(current);

            file << current + 1 << " ";

            GraphNode* temp = adjacencyList[current];

            while (temp != nullptr)
            {
                int neighbor = temp->vertex;

                if (!visited[neighbor])
                {
                    visited[neighbor] = true;
                    q.enqueue(neighbor);
                }

                temp = temp->next;
            }
        }

        file << endl;
        delete[] visited;
    }

    void writeDFS(ofstream& file, int start)
    {
        bool* visited = new bool[vertices];

        for (int i = 0; i < vertices; i++)
            visited[i] = false;

        Stack s;
        s.push(start);

        file << "DFS Traversal: ";

        while (!s.isEmpty())
        {
            int current;
            s.pop(current);

            if (!visited[current])
            {
                visited[current] = true;
                file << current + 1 << " ";

                GraphNode* temp = adjacencyList[current];

                while (temp != nullptr)
                {
                    int neighbor = temp->vertex;

                    if (!visited[neighbor])
                        s.push(neighbor);

                    temp = temp->next;
                }
            }
        }

        file << endl;
        delete[] visited;
    }

public:

    Graph(int v)
    {
        vertices = v;
        adjacencyList = new GraphNode * [vertices];

        for (int i = 0; i < vertices; i++)
            adjacencyList[i] = nullptr;
    }

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

   
    void addEdge(int source, int destination)
    {
        if (source < 0 || source >= vertices ||
            destination < 0 || destination >= vertices)
        {
            cout << "Invalid vertex!\n";
            return;
        }

       
        GraphNode* current = adjacencyList[source];

        while (current != nullptr)
        {
            if (current->vertex == destination)
                break;

            current = current->next;
        }

        GraphNode* newNode = new GraphNode;

        newNode->vertex = destination;
        newNode->next = adjacencyList[source];

        adjacencyList[source] = newNode;
    }

    void display()
    {
        cout << "\nGESTURE GRAPH\n";

        for (int i = 0; i < vertices; i++)
        {
            cout << "Gesture " << i + 1 << ": ";

            GraphNode* current = adjacencyList[i];

            while (current != nullptr)
            {
                cout << current->vertex + 1;

                if (current->next != nullptr)
                    cout << " -> ";

                current = current->next;
            }

            cout << endl;
        }
    }

    void BFS(int start)
    {
        if (start < 0 || start >= vertices)
        {
            cout << "Invalid starting vertex!\n";
            return;
        }

        bool* visited = new bool[vertices];

        for (int i = 0; i < vertices; i++)
            visited[i] = false;

        VertexQueue q(vertices);

        visited[start] = true;
        q.enqueue(start);

        cout << "BFS Traversal: ";

        while (!q.isEmpty())
        {
            int current;
            q.dequeue(current);

            cout << current + 1 << " ";

            GraphNode* temp = adjacencyList[current];

            while (temp != nullptr)
            {
                int neighbor = temp->vertex;

                if (!visited[neighbor])
                {
                    visited[neighbor] = true;
                    q.enqueue(neighbor);
                }

                temp = temp->next;
            }
        }

        cout << endl;
        delete[] visited;
    }

    void DFS(int start)
    {
        if (start < 0 || start >= vertices)
        {
            cout << "Invalid starting vertex!\n";
            return;
        }

        bool* visited = new bool[vertices];

        for (int i = 0; i < vertices; i++)
            visited[i] = false;

        Stack s;
        s.push(start);

        cout << "DFS Traversal: ";

        while (!s.isEmpty())
        {
            int current;
            s.pop(current);

            if (!visited[current])
            {
                visited[current] = true;

                cout << current + 1 << " ";

                GraphNode* temp = adjacencyList[current];

                while (temp != nullptr)
                {
                    int neighbor = temp->vertex;

                    if (!visited[neighbor])
                        s.push(neighbor);

                    temp = temp->next;
                }
            }
        }

        cout << endl;
        delete[] visited;
    }

    void saveReport(const string& filename, int start)
    {
        ofstream file(filename);

        if (!file.is_open())
        {
            cout << "Could not create graph report!\n";
            return;
        }

        file << "GHOST HAND TRACKING - GRAPH REPORT\n";
        file << "==================================\n\n";

        file << "GESTURE MAPPING:\n";
        file << "1 = Open Palm\n";
        file << "2 = Fist\n";
        file << "3 = Peace\n";
        file << "4 = Pointing\n";
        file << "5 = Thumbs Up\n\n";

        file << "ADJACENCY LIST:\n";

        for (int i = 0; i < vertices; i++)
        {
            file << "Gesture " << i + 1 << ": ";

            GraphNode* current = adjacencyList[i];

            if (current == nullptr)
                file << "No outgoing transitions";

            while (current != nullptr)
            {
                file << current->vertex + 1;

                if (current->next != nullptr)
                    file << " -> ";

                current = current->next;
            }

            file << endl;
        }

        file << "\n";

        if (start >= 0 && start < vertices)
        {
            writeBFS(file, start);
            writeDFS(file, start);
        }
        else
        {
            file << "No gesture history available for traversal.\n";
        }

        file.close();

        cout << "Graph report saved successfully!\n";
    }

    
    ~Graph()
    {
        for (int i = 0; i < vertices; i++)
        {
            GraphNode* current = adjacencyList[i];

            while (current != nullptr)
            {
                GraphNode* temp = current;
                current = current->next;
                delete temp;
            }
        }

        delete[] adjacencyList;
    }
};

Graph gestureGraph(5);

int graphStartGesture = 0;
int previousGestureNumber = 0;
  
void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
    glViewport(0, 0, width, height);

}
unsigned int compileShader(unsigned int type, const char* source) {
    unsigned int shader = glCreateShader(type);


    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);

    int success;

    char infoLog[512];

    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

    if (!success) {
        glGetShaderInfoLog(shader, 512, NULL, infoLog);

        cout << "SHADER ERROR:\n" << infoLog << endl;
    }
    return shader;

}

unsigned int createShaderProgram() {

    
    const char* vertexShaderSource = R"(
#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

out vec3 vertexColor;

uniform float angle;
uniform float handOffsetX;
uniform float handOffsetY;
uniform float cubeScale;
void main()
{
    float c = cos(angle);
    float s = sin(angle);

    float x = aPos.x * c - aPos.z * s;
    float z = aPos.x * s + aPos.z * c;

    float c2 = cos(angle * 0.7);
    float s2 = sin(angle * 0.7);

    float y2 = aPos.y * c2 - z * s2;
    float z2 = aPos.y * s2 + z * c2;

    float depth = 3.0 - z2;

    gl_Position = vec4(
        x*cubeScale * 1.6 / depth + handOffsetX,
        y2*cubeScale * 1.6 / depth + handOffsetY,
        1.0 - 0.2 / depth,
        1.0
    );

    vertexColor = aColor;
}
)";


    const char* fragmentShaderSource = R"(
#version 330 core

in vec3 vertexColor;

out vec4 FragColor;

void main()
{
    FragColor = vec4(vertexColor, 1.0);
}
)";

    unsigned int vertexShader =
        compileShader(GL_VERTEX_SHADER, vertexShaderSource);

    unsigned int fragmentShader =
        compileShader(GL_FRAGMENT_SHADER, fragmentShaderSource);

    unsigned int program = glCreateProgram();

    glAttachShader(program, vertexShader);
    glAttachShader(program, fragmentShader);

    glLinkProgram(program);

    int success;
    char infoLog[512];

    glGetProgramiv(program, GL_LINK_STATUS, &success);

    if (!success) {
        glGetProgramInfoLog(program, 512, NULL, infoLog);
        cout << "Program Link Error:\n" << infoLog << endl;
    }

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    return program;
}


void test_palm_inference()
{
    try
    {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "GhostHandTracking");

        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL
        );

        Ort::Session session(
            env,
            L"E:\\HAND_TRACKING\\models\\palm_detection_mediapipe_2023feb.onnx",
            options
        );

        cout << "\n Loading Hand Landmark Model......" << endl;
        Ort::Session handSession(env, L"E:\\HAND_TRACKING\\models\\handpose_estimation_mediapipe_2023feb.onnx", options);
        cout << "\n========== HAND MODEL DETAILS ==========" << endl;

        cout << "Input count: "
            << handSession.GetInputCount() << endl;

        cout << "Output count: "
            << handSession.GetOutputCount() << endl;

        Ort::AllocatorWithDefaultOptions checkAllocator;

        for (size_t i = 0; i < handSession.GetInputCount(); i++)
        {
            auto name = handSession.GetInputNameAllocated(i, checkAllocator);

            cout << "Actual Input [" << i << "]: "
                << name.get() << endl;
        }

        for (size_t i = 0; i < handSession.GetOutputCount(); i++)
        {
            auto name = handSession.GetOutputNameAllocated(i, checkAllocator);

            cout << "Actual Output [" << i << "]: "
                << name.get() << endl;
        }

        cout << "========================================" << endl;

        cout << "HAND LANDMARK MODEL LOADED SUCCESSFULLY" << endl;
        Ort::AllocatorWithDefaultOptions handAllocator;

        cout << "\n--- HAND MODEL INPUTS ---" << endl;

        for (size_t i = 0; i < handSession.GetInputCount(); i++)
        {
            auto name = handSession.GetInputNameAllocated(i, handAllocator);

            cout << "Input " << i << ": " << name.get() << endl;
        }

        cout << "\n--- HAND MODEL OUTPUTS ---" << endl;

        for (size_t i = 0; i < handSession.GetOutputCount(); i++)
        {
            auto name = handSession.GetOutputNameAllocated(i, handAllocator);

            cout << "Output " << i << ": " << name.get() << endl;
        }

        Ort::AllocatorWithDefaultOptions allocator;

        auto inputName = session.GetInputNameAllocated(0, allocator);
        auto outputName0 = session.GetOutputNameAllocated(0, allocator);
        auto outputName1 = session.GetOutputNameAllocated(1, allocator);

        const char* inputNames[] = { inputName.get() };
        const char* outputNames[] = {
            outputName0.get(),
            outputName1.get()
        };

        
        vector<cv::Point2f> anchors;
        anchors.reserve(2016);

        
        for (int y = 0; y < 24; y++)
        {
            for (int x = 0; x < 24; x++)
            {
                for (int a = 0; a < 2; a++)
                {
                    anchors.push_back(cv::Point2f(
                        (x + 0.5f) / 24.0f,
                        (y + 0.5f) / 24.0f
                    ));
                }
            }
        }

       
        for (int y = 0; y < 12; y++)
        {
            for (int x = 0; x < 12; x++)
            {
                for (int a = 0; a < 6; a++)
                {
                    anchors.push_back(cv::Point2f(
                        (x + 0.5f) / 12.0f,
                        (y + 0.5f) / 12.0f
                    ));
                }
            }
        }

        cout << "Total anchors: " << anchors.size() << endl;

        int64_t inputShape[] = { 1, 192, 192, 3 };

        Ort::MemoryInfo memoryInfo =
            Ort::MemoryInfo::CreateCpu(
                OrtArenaAllocator,
                OrtMemTypeDefault
            );

        cv::VideoCapture cap(0, cv::CAP_DSHOW);
        cout << "CAMERA THREAD STARTED" << endl;
        cout << "Camera opened: " << cap.isOpened() << endl;
        cout << "ghostRunning: " << ghostRunning << endl;

        if (!cap.isOpened())
        {
            cout << "Could not open camera!" << endl;
            return;
        }

        cout << "Palm detection started. Press Q to quit." << endl;

        cv::Mat frame;

        while (ghostRunning)
        {
            cap >> frame;

            if (frame.empty())
                break;

            int originalWidth = frame.cols;
            int originalHeight = frame.rows;

            
            float ratio = min(
                192.0f / originalWidth,
                192.0f / originalHeight
            );

            int newWidth = static_cast<int>(originalWidth * ratio);
            int newHeight = static_cast<int>(originalHeight * ratio);

            cv::Mat resized;
            cv::resize(
                frame,
                resized,
                cv::Size(newWidth, newHeight)
            );

            int padX = (192 - newWidth) / 2;
            int padY = (192 - newHeight) / 2;

            cv::Mat padded;

            cv::copyMakeBorder(
                resized,
                padded,
                padY,
                192 - newHeight - padY,
                padX,
                192 - newWidth - padX,
                cv::BORDER_CONSTANT,
                cv::Scalar(0, 0, 0)
            );

           
            cv::Mat rgb;
            cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

         
            cv::Mat normalized;
            rgb.convertTo(normalized, CV_32FC3, 1.0 / 255.0);

            vector<float> inputData(192 * 192 * 3);

            memcpy(
                inputData.data(),
                normalized.data,
                inputData.size() * sizeof(float)
            );

            Ort::Value inputTensor =
                Ort::Value::CreateTensor<float>(
                    memoryInfo,
                    inputData.data(),
                    inputData.size(),
                    inputShape,
                    4
                );

           
            auto outputs = session.Run(
                Ort::RunOptions{ nullptr },
                inputNames,
                &inputTensor,
                1,
                outputNames,
                2
            );

            float* boxData =
                outputs[0].GetTensorMutableData<float>();

            float* scoreData =
                outputs[1].GetTensorMutableData<float>();

            vector<cv::Rect> boxes;
            vector<float> scores;

            vector<vector<cv::Point2f>> palmPoints;

            float scale = max(
                originalWidth,
                originalHeight
            );

            
            for (int i = 0; i < 2016; i++)
            {
                float score = 1.0f /
                    (1.0f + exp(-scoreData[i]));

                if (score < 0.5f)
                    continue;

                float* prediction = &boxData[i * 18];

                cv::Point2f anchor = anchors[i];

                float centerX =
                    (prediction[0] / 192.0f + anchor.x) * scale
                    - padX / ratio;

                float centerY =
                    (prediction[1] / 192.0f + anchor.y) * scale
                    - padY / ratio;

                float width =
                    prediction[2] / 192.0f * scale;

                float height =
                    prediction[3] / 192.0f * scale;

                int left = static_cast<int>(centerX - width / 2);
                int top = static_cast<int>(centerY - height / 2);

                int boxWidth = max(1, static_cast<int>(width));
                int boxHeight = max(1, static_cast<int>(height));

                boxes.push_back(
                    cv::Rect(left, top, boxWidth, boxHeight)
                );

                scores.push_back(score);

                
                vector<cv::Point2f> points;

                for (int j = 0; j < 7; j++)
                {
                    float x =
                        (prediction[4 + j * 2] / 192.0f
                            + anchor.x) * scale - padX / ratio;

                    float y =
                        (prediction[5 + j * 2] / 192.0f
                            + anchor.y) * scale - padY / ratio;

                    points.push_back(cv::Point2f(x, y));
                }

                palmPoints.push_back(points);
            }

            
            vector<int> selected;

            cv::dnn::NMSBoxes(
                boxes,
                scores,
                0.5f,
                0.3f,
                selected
            );

           
            for (int index : selected)
            {
                cv::Rect box = boxes[index] &
                    cv::Rect(0, 0, frame.cols, frame.rows);

                if (box.width <= 0 || box.height <= 0)
                    continue;

                cv::rectangle(
                    frame,
                    box,
                    cv::Scalar(0, 255, 0),
                    2
                );

                cv::putText(
                    frame,
                    cv::format("Palm: %.2f", scores[index]),
                    cv::Point(box.x, max(20, box.y - 10)),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.6,
                    cv::Scalar(0, 255, 0),
                    2
                );

                for (const auto& point : palmPoints[index])
                {
                    cv::circle(
                        frame,
                        point,
                        3,
                        cv::Scalar(0, 0, 255),
                        -1
                    );
                }
                cv::Point2f bias;

                cv::Mat palmCrop = cropAndpadFormPalm(
                    frame,
                    boxes[index],
                    true,
                    bias
                );

                if (!palmCrop.empty())
                {
                   
                    std::vector<cv::Point2f> rotatedPoints;
                    cv::Mat inverseRotationMatrix;

                    cv::Mat rotatedCrop = rotateHand(
                        palmCrop,
                        palmPoints[index],
                        bias,
                        rotatedPoints,
                        inverseRotationMatrix
                    );
                    if (!rotatedCrop.empty())
                    {
                        cv::imshow("Palm Crop", palmCrop);
                        cv::imshow("Rotated Palm", rotatedCrop);

                        cv::Rect rotatedPalmBox = cv::boundingRect(rotatedPoints);

                        cv::Point2f secondBias;

                        cv::Mat handCrop = cropAndpadFormPalm(rotatedCrop, rotatedPalmBox, false, secondBias);

                        if (!handCrop.empty()) {
                            cv::Mat resizedHand;

                            cv::resize(
                                handCrop, resizedHand, cv::Size(224, 224), 0, 0, cv::INTER_AREA
                            );

                            cv::Mat rgbHand;
                            cv::cvtColor(resizedHand, rgbHand, cv::COLOR_BGR2RGB);
                            cv::Mat normalizedHand;

                            rgbHand.convertTo(
                                normalizedHand, CV_32FC3, 1.0 / 255.0
                            );
                            float handConfidence = 0.0f;

                            std::vector<cv::Point3f> handLandmarks = runHandInterference(handSession, normalizedHand, handConfidence);

                            std::vector<cv::Point2f> originalLandmarks;

                            double a = inverseRotationMatrix.at<double>(0, 0);

                            double b = inverseRotationMatrix.at<double>(0, 1);

                            double tx = inverseRotationMatrix.at<double>(0, 2);

                            double c = inverseRotationMatrix.at<double>(1, 0);

                            double d = inverseRotationMatrix.at<double>(1, 1);

                            double ty = inverseRotationMatrix.at<double>(1, 2);

                            float scaleX = handCrop.cols / 224.0f;

                            float scaleY = handCrop.rows / 224.0f;

                            for (const auto& landmark : handLandmarks) {
                                float handX = landmark.x * scaleX;
                                float handY = landmark.y * scaleY;

                                float rotatedX = handX + secondBias.x;

                                float rotatedY = handY + secondBias.y;

                                float palmX = a * rotatedX + b * rotatedY + tx;

                                float palmY = c * rotatedX + d * rotatedY + ty;

                                float originalX = palmX + bias.x;

                                float originalY = palmY + bias.y;

                                originalLandmarks.push_back(cv::Point2f(originalX, originalY));

                            }
                            for (const auto& point : originalLandmarks) {
                                cv::circle(frame, point, 5, cv::Scalar(0, 0, 255), -1);


                            }

                            cv::Mat landmarkView = resizedHand.clone();

                            if (handConfidence >= 0.8f && handLandmarks.size() == 21) {
                                const int connections[][2] = {
                                    {0 , 1} , {1 ,2} , {2 ,3} , {3 , 4},
                                    {0, 5}   ,{5 ,6} , {6 ,7} , {7 , 8},
                                    {0,  9}  ,{9, 10} , {10 , 11} , {11 , 12},
                                    {0 , 13} , {13 , 14}  , {14  ,15} , {15 , 16},
                                    {0 , 17} , {17 , 18} , {18 , 19} , {19 , 20},
                                    {5 , 9} , {9 , 13} , {13 , 17}
                                };
                                for (const auto& connection : connections) {
                                    int startPoint = connection[0];
                                    int endPoint = connection[1];

                                    cv::line(frame, originalLandmarks[startPoint], originalLandmarks[endPoint], cv::Scalar(0, 255, 0), 2);
                                }
                                for (const auto& connection : connections) {
                                    int startPoint = connection[0];
                                    int endPoint = connection[1];

                                    cv::line(
                                        landmarkView,
                                        cv::Point(
                                            static_cast<int>(handLandmarks[startPoint].x),
                                            static_cast<int>(handLandmarks[startPoint].y)
                                        ),
                                        cv::Point(
                                            static_cast<int>(handLandmarks[endPoint].x),
                                            static_cast<int>(handLandmarks[endPoint].y)
                                        ),
                                        cv::Scalar(0, 255, 0),
                                        2
                                    );
                                }
                                for (const auto& point : handLandmarks)
                                {
                                    cv::circle(
                                        landmarkView,
                                        cv::Point(
                                            static_cast<int>(point.x),
                                            static_cast<int>(point.y)
                                        ),
                                        3,
                                        cv::Scalar(0, 255, 0),
                                        -1
                                    );
                                }
                                cv::putText(landmarkView, cv::format("Hand : %.2f", handConfidence), cv::Point(5, 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);

                                float thumbAngle = calculateFingerAngle(handLandmarks[2], handLandmarks[3], handLandmarks[4]);

                                float indexAngle = calculateFingerAngle(handLandmarks[5], handLandmarks[6], handLandmarks[7]);

                                float middleAngle = calculateFingerAngle(handLandmarks[9], handLandmarks[10], handLandmarks[11]);

                                float ringAngle = calculateFingerAngle(handLandmarks[13], handLandmarks[14], handLandmarks[15]);

                                float littleAngle = calculateFingerAngle(handLandmarks[17], handLandmarks[18], handLandmarks[19]);

                                const float OPEN_ANGLE_THRESHOLD = 155.0f;

                                bool thumbOpen = thumbAngle >= OPEN_ANGLE_THRESHOLD;

                                bool indexOpen = indexAngle >= OPEN_ANGLE_THRESHOLD;

                                bool middleOpen = middleAngle >= OPEN_ANGLE_THRESHOLD;

                                bool ringOpen = ringAngle >= OPEN_ANGLE_THRESHOLD;

                                bool littleOpen = littleAngle >= OPEN_ANGLE_THRESHOLD;

                                std::string fingerStatus = "T:" + std::to_string(thumbOpen) + " I:" + std::to_string(indexOpen) + " M:" + std::to_string(middleOpen) +
                                    " R:" + std::to_string(ringOpen) + " L:" + std::to_string(littleOpen);

                                cv::putText(landmarkView, fingerStatus, cv::Point(5, 20), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 0, 0), 1);

                                std::string currentGesture = recognizeGesture(thumbOpen, indexOpen, middleOpen, ringOpen, littleOpen);
                                gestureQueue.enqueue(currentGesture);

                                std::string stableGesture = gestureQueue.getMostFrequent();
                                

                                static std::string lastRecordedGesture = "";

                                if (stableGesture != "Unknown" &&
                                    stableGesture != lastRecordedGesture)
                                {
                                    int gestureNumber = gestureToNumber(stableGesture);

                                    if (gestureNumber != 0)
                                    {
                                        {
                                            std::lock_guard<std::mutex> lock(gestureHistoryMutex);

                                          
                                            gestureHistory.insertAtEnd(gestureNumber);

                                            gestureBST.insert(gestureNumber);

                                         
                                            if (graphStartGesture == 0)
                                                graphStartGesture = gestureNumber;

                                            
                                            if (previousGestureNumber != 0)
                                            {
                                                gestureGraph.addEdge(
                                                    previousGestureNumber - 1,
                                                    gestureNumber - 1
                                                );
                                            }

                                            previousGestureNumber = gestureNumber;

                                            
                                            gestureHistory.saveToFile(
                                                "E:\\HAND_TRACKING\\gesture_history.txt"
                                            );

                                           
                                            gestureBST.saveTraversalsToFile(
                                                "E:\\HAND_TRACKING\\bst_report.txt"
                                            );

                                            
                                            gestureGraph.saveReport(
                                                "E:\\HAND_TRACKING\\graph_report.txt",
                                                graphStartGesture - 1
                                            );
                                        }

                                        std::cout << "Recorded: "
                                            << stableGesture << std::endl;

                                        lastRecordedGesture = stableGesture;
                                    }
                                }

                                std::lock_guard<std::mutex> lock(ghostMutex);

                                ghostGesture = stableGesture;


                                if (!originalLandmarks.empty()) {
                                    ghostHandX = (originalLandmarks[0].x / frame.cols) * 2.0f - 1.0f;

                                    ghostHandY = 1.0f - (originalLandmarks[0].y / frame.rows) * 2.0f;
                                }

                                cv::putText(landmarkView, "Gesture:" + stableGesture, cv::Point(5, 45), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2);

                                cv::putText(frame, "Gesture: " + stableGesture, cv::Point(30, 50), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 255), 2);

                                cv::putText(landmarkView, "Gesture:" + currentGesture, cv::Point(5, 45), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2);

                                cv::putText(frame, "Gesture: " + currentGesture, cv::Point(30, 50), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(0, 255, 255), 2);

                            }
                            cv::imshow("21 Hand Landmarks", landmarkView);

                            cv::imshow("Palm Crop", palmCrop);

                            cv::imshow("Rotated Palm", rotatedCrop);

                            cv::imshow("Second Hand Show", handCrop);

                            cv::imshow("224x224 Hand Input", resizedHand);
                        }


                    }

                }
            }

            cv::imshow("Ghost Palm Detection", frame);

            if (cv::waitKey(1) == 'q') {
                ghostRunning = false;

                break;
            }
        }

        cap.release();
        cv::destroyAllWindows();
    }
    catch (const Ort::Exception& e)
    {
        cerr << "ONNX Error: " << e.what() << endl;
    }
    cv::Point2f bias;
    cout << "CAMERA FUNCTION EXITED" << endl;
}
void loadGraphFromHistory()
{
    ifstream file(
        "E:\\HAND_TRACKING\\gesture_history.txt"
    );

    if (!file.is_open())
    {
        cout << "Gesture history file not found!\n";
        return;
    }

    int gestureNumber;

    while (file >> gestureNumber)
    {
        if (gestureNumber >= 1 && gestureNumber <= 5)
        {
            
            if (graphStartGesture == 0)
                graphStartGesture = gestureNumber;

            
            if (previousGestureNumber != 0)
            {
                gestureGraph.addEdge(
                    previousGestureNumber - 1,
                    gestureNumber - 1
                );
            }

            previousGestureNumber = gestureNumber;
        }
    }

    file.close();

    cout << "Graph rebuilt from gesture history!\n";

    gestureGraph.display();

    gestureGraph.saveReport(
        "E:\\HAND_TRACKING\\graph_report.txt",
        graphStartGesture - 1
    );
}

int main()
{
    
    if (!glfwInit())
    {
        cout << "GLFW initialization failed!" << endl;
        return -1;
    }

    
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

   
    GLFWwindow* window = glfwCreateWindow(
        1000, 700,
        "GHOST - 3D Environment",
        NULL, NULL
    );

    if (window == NULL)
    {
        cout << "Window creation failed!" << endl;
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);

    
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        cout << "GLAD initialization failed!" << endl;

        glfwDestroyWindow(window);
        glfwTerminate();

        return -1;
    }

    cout << "OpenGL: " << glGetString(GL_VERSION) << endl;

    glfwSetFramebufferSizeCallback(
        window,
        framebuffer_size_callback
    );

    glViewport(0, 0, 1000, 700);

    
    glEnable(GL_DEPTH_TEST);

    
    float vertices[] =
    {
        -0.5f,-0.5f,-0.5f, 1.0f,0.0f,0.0f,
         0.5f,-0.5f,-0.5f, 0.0f,1.0f,0.0f,
         0.5f, 0.5f,-0.5f, 0.0f,0.0f,1.0f,
        -0.5f, 0.5f,-0.5f, 1.0f,1.0f,0.0f,

        -0.5f,-0.5f, 0.5f, 1.0f,0.0f,1.0f,
         0.5f,-0.5f, 0.5f, 0.0f,1.0f,1.0f,
         0.5f, 0.5f, 0.5f, 1.0f,0.5f,0.0f,
        -0.5f, 0.5f, 0.5f, 1.0f,1.0f,1.0f
    };

    
    unsigned int indices[] =
    {
        4,5,6, 6,7,4,
        0,2,1, 2,0,3,
        1,2,6, 6,5,1,
        0,4,7, 7,3,0,
        3,7,6, 6,2,3,
        0,1,5, 5,4,0
    };

    
    unsigned int VAO, VBO, EBO;

    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glGenBuffers(1, &EBO);

    glBindVertexArray(VAO);

    glBindBuffer(GL_ARRAY_BUFFER, VBO);

    glBufferData(
        GL_ARRAY_BUFFER,
        sizeof(vertices),
        vertices,
        GL_STATIC_DRAW
    );

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);

    glBufferData(
        GL_ELEMENT_ARRAY_BUFFER,
        sizeof(indices),
        indices,
        GL_STATIC_DRAW
    );

    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE,
        6 * sizeof(float), (void*)0
    );

    glEnableVertexAttribArray(0);

   
    glVertexAttribPointer(
        1, 3, GL_FLOAT, GL_FALSE,
        6 * sizeof(float), (void*)(3 * sizeof(float))
    );

    glEnableVertexAttribArray(1);

    
    unsigned int shaderProgram = createShaderProgram();

    int angleLocation = glGetUniformLocation(
        shaderProgram, "angle"
    );

    int handOffsetXLoc = glGetUniformLocation(
        shaderProgram, "handOffsetX"
    );

    int handOffsetYLoc = glGetUniformLocation(
        shaderProgram, "handOffsetY"
    );

    int cubeScaleLoc = glGetUniformLocation(
        shaderProgram, "cubeScale"
    );

    cout << "3D cube renderer initialized!" << endl;

    
    loadGestureHistory();
    loadBSTFromHistory();


    
    std::thread cameraThread(test_palm_inference);

   
    float angle = 0.0f;
    float smoothHandX = 0.0f;
    float smoothHandY = 0.0f;
    float currentScale = 1.0f;

    std::string lastControlGesture = "Unknown";

  
    static bool uWasPressed = false;
    static bool hWasPressed = false;

   
    while (!glfwWindowShouldClose(window))
    {
        glClearColor(0.03f, 0.03f, 0.08f, 1.0f);

        glClear(
            GL_COLOR_BUFFER_BIT |
            GL_DEPTH_BUFFER_BIT
        );

       
        glUseProgram(shaderProgram);

        
        std::string currentGesture;
        float handX = 0.0f;
        float handY = 0.0f;

        {
            std::lock_guard<std::mutex> lock(ghostMutex);

            currentGesture = ghostGesture;
            handX = ghostHandX;
            handY = ghostHandY;
        }

       
        bool uIsPressed =
            glfwGetKey(window, GLFW_KEY_U) == GLFW_PRESS;

        if (uIsPressed && !uWasPressed)
        {
            int previousState;

            if (cubeUndoStack.pop(previousState))
            {
                currentRotationMode = previousState / 10;
                currentScaleMode = previousState % 10;

                lastControlGesture = currentGesture;

                std::cout << "Cube state restored!" << std::endl;
            }
            else
            {
                std::cout << "Nothing to undo!" << std::endl;
            }
        }

        uWasPressed = uIsPressed;

        bool hIsPressed =
            glfwGetKey(window, GLFW_KEY_H) == GLFW_PRESS;

        if (hIsPressed && !hWasPressed)
        {
            showGestureHistory();
        }

        hWasPressed = hIsPressed;


        smoothHandX =
            0.8f * handX + 0.2f * smoothHandX;

        smoothHandY =
            0.8f * handY + 0.2f * smoothHandY;

        glUniform1f(handOffsetXLoc, smoothHandX * 0.5f);
        glUniform1f(handOffsetYLoc, smoothHandY * 0.5f);

      
        if (currentGesture != lastControlGesture)
        {
            int newRotationMode = currentRotationMode;
            int newScaleMode = currentScaleMode;

            
            if (currentGesture == "Fist")
            {
                newRotationMode = 1;
            }
            else if (currentGesture == "Peace")
            {
                newRotationMode = 2;
            }
            else if (currentGesture == "Open Palm")
            {
                newRotationMode = 0;
            }

         
            if (currentGesture == "Thumbs Up")
            {
                newScaleMode = 1;
            }
            else if (currentGesture == "Open Palm")
            {
                newScaleMode = 0;
            }


            if (newRotationMode != currentRotationMode ||
                newScaleMode != currentScaleMode)
            {
                if (!cubeUndoStack.isFull())
                {
                    int previousState =
                        currentRotationMode * 10 +
                        currentScaleMode;

                    cubeUndoStack.push(previousState);
                }

                currentRotationMode = newRotationMode;
                currentScaleMode = newScaleMode;
            }

            lastControlGesture = currentGesture;
        }


        float rotationSpeed = 0.01f;

        if (currentRotationMode == 1)
        {
            rotationSpeed = 0.0f;
        }
        else if (currentRotationMode == 2)
        {
            rotationSpeed = 0.05f;
        }
        else
        {
            rotationSpeed = 0.01f;
        }

        angle += rotationSpeed;

        glUniform1f(angleLocation, angle);

        float targetScale = 1.0f;

        if (currentScaleMode == 1)
        {
            targetScale = 1.5f;
        }

        currentScale +=
            (targetScale - currentScale) * 0.1f;

        glUniform1f(cubeScaleLoc, currentScale);


        glBindVertexArray(VAO);

        glDrawElements(
            GL_TRIANGLES,
            36,
            GL_UNSIGNED_INT,
            0
        );

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

  
    ghostRunning = false;

    if (cameraThread.joinable())
    {
        cameraThread.join();
    }

    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteBuffers(1, &EBO);
    glDeleteProgram(shaderProgram);

    glfwDestroyWindow(window);
    glfwTerminate();

    saveGestureHistory();

    return 0;
}
