#include <string>
#include <stdexcept>

#include "json_parser.h"
#include "cJSON.h"

namespace omni {

std::string JsonParser::getString(cJSON* obj, const char* key) 
{
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item) 
    {
        throw std::runtime_error(std::string("Missing field: ") + key);
    }
    
    if (cJSON_IsString(item)) 
    {
        return item->valuestring ? item->valuestring : "";
    }
    else if (cJSON_IsNull(item))
    {
        return "";
    }
    else
    {
        throw std::runtime_error(std::string("Field is not a string: ") + key);
    }
}

std::string JsonParser::getStringOptional(cJSON* obj, const char* key, std::string optional) 
{
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item) 
    {
        return optional;
    }
    
    if (cJSON_IsString(item)) 
    {
        return item->valuestring ? item->valuestring : "";
    }
    else if (cJSON_IsNull(item))
    {
        return "";
    }
    else
    {
        throw std::runtime_error(std::string("Field is not a string: ") + key);
    }
}

bool JsonParser::getBool(cJSON* obj, const char* key) 
{
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item || !cJSON_IsBool(item)) 
    {
        throw std::runtime_error(std::string("Missing or invalid boolean field: ") + key);
    }
    return cJSON_IsTrue(item);
}

bool JsonParser::getBoolOptional(cJSON* obj, const char* key, bool optional)
{
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item) {
        return optional;
    }

    if (cJSON_IsBool(item)) {
        return cJSON_IsTrue(item);
    } else if (cJSON_IsNull(item)) {
        return false;
    } else {
        throw std::runtime_error(std::string("Field is not a boolean: ") + key);
    }
}

int JsonParser::getInt(cJSON* obj, const char* key) 
{
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item || !cJSON_IsNumber(item)) 
    {
        throw std::runtime_error(std::string("Missing or invalid integer field: ") + key);
    }
    return item->valueint;
}

int JsonParser::getIntOptional(cJSON* obj, const char* key, int optional, int def) 
{
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item) 
    {
        return optional;
    }

    if (cJSON_IsNumber(item)) 
    {
        return item->valueint ? item->valueint : def;
    }
    else if (cJSON_IsNull(item))
    {
        return def;
    }
    else
    {
        throw std::runtime_error(std::string("Field is not a int: ") + key);
    }
}

float JsonParser::getFloat(cJSON* obj, const char* key)
{
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item || !cJSON_IsNumber(item))
    {
        throw std::runtime_error(std::string("Missing or invalid float field: ") + key);
    }
    return (float)item->valuedouble;
}

double JsonParser::getDouble(cJSON* obj, const char* key)
{
    cJSON* item = cJSON_GetObjectItem(obj, key);
    if (!item || !cJSON_IsNumber(item))
    {
        throw std::runtime_error(std::string("Missing or invalid double field: ") + key);
    }
    return item->valuedouble;
}

std::vector<float> JsonParser::getFloatArray(cJSON* obj, const char* key) {
    cJSON* arr = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!arr || !cJSON_IsArray(arr))
        throw std::runtime_error(std::string("JsonParser: missing or non-array key: ") + key);

    std::vector<float> result;
    cJSON* item = nullptr;
    cJSON_ArrayForEach(item, arr) {
        if (!cJSON_IsNumber(item))
            throw std::runtime_error(std::string("JsonParser: non-number element in array: ") + key);
        result.push_back((float)item->valuedouble);
    }
    return result;
}

std::vector<int> JsonParser::getIntArray(cJSON* obj, const char* key) {
    cJSON* arr = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!arr || !cJSON_IsArray(arr))
        throw std::runtime_error(std::string("JsonParser: missing or non-array key: ") + key);

    std::vector<int> result;
    cJSON* item = nullptr;
    cJSON_ArrayForEach(item, arr) {
        if (!cJSON_IsNumber(item))
            throw std::runtime_error(std::string("JsonParser: non-number element in array: ") + key);
        result.push_back(item->valueint);
    }
    return result;
}

cJSON* JsonParser::getObject(cJSON* obj, const char* key) {
    cJSON* item = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!item || !cJSON_IsObject(item))
        throw std::runtime_error(std::string("JsonParser: missing or non-object key: ") + key);
    return item;
}

std::vector<std::string> JsonParser::getStringArray(cJSON* obj, const char* key) {
    cJSON* arr = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!arr || !cJSON_IsArray(arr))
        throw std::runtime_error(std::string("JsonParser: missing or non-array key: ") + key);

    std::vector<std::string> result;
    cJSON* item = nullptr;
    cJSON_ArrayForEach(item, arr) {
        if (!cJSON_IsString(item))
            throw std::runtime_error(std::string("JsonParser: non-string element in array: ") + key);
        result.push_back(item->valuestring);
    }
    return result;
}

std::vector<std::string> JsonParser::getStringArrayOptional(cJSON* obj, const char* key, std::vector<std::string> optional) {
    cJSON* arr = cJSON_GetObjectItemCaseSensitive(obj, key);
    if (!arr || !cJSON_IsArray(arr))
        return optional;

    std::vector<std::string> result;
    cJSON* item = nullptr;
    cJSON_ArrayForEach(item, arr) {
        if (!cJSON_IsString(item)) return optional;
        result.push_back(item->valuestring);
    }
    return result;
}

} // namespace omni
